"""Training pipeline: selection on the validation pool, cross-validation, final fit, optional tuning.

Split protocol (by ENGINE id, never by row), rule R3:
  1. cv_pool / val_pool: a seeded, engine-disjoint split of the official training engines.
  2. SELECTION: fresh Preprocessor + model fitted on cv_pool; XGBoost and deep early stopping use ONLY the
     validation CUT windows. val_cut RMSE is the primary selection metric, val_window RMSE a diagnostic.
  3. CV: GroupKFold WITHIN cv_pool, a fresh Preprocessor in EVERY fold (fit on that fold's training engines),
     fixed hyperparameters, no early stopping. The result is a stability estimate, not a ranking.
  4. FINAL: a fresh Preprocessor on ALL official training engines, retrained with the chosen settings.
Only data_loader.load_train is used here; official evaluation files are never touched (rule R4).
Models are ranked by src/selection.py alone.
"""
from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import platform
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config, data_loader, features, metrics, models, selection
from src.deep_models import DeepRegressor, deep_skip_reason
from src.preprocessing import Preprocessor

logger = logging.getLogger(__name__)

OPTIMISTIC_NOTE = ("optimistic: validation cuts were used for early stopping and selection; "
                   "with a small validation pool the cut-based RMSE is noisy")
CV_KEYS = ("cv_window_rmse_mean", "cv_window_rmse_std", "cv_cut_rmse_mean", "cv_cut_rmse_std")


# ---------------------------------------------------------------- small helpers
def _is_deep(model_name: str) -> bool:
    return model_name.startswith("deep_")


def _with_subset(subset: str, cfg: dict) -> dict:
    """A private copy of cfg whose 'subset' is the one we were asked for (the cluster count depends on it)."""
    out = copy.deepcopy(cfg)
    out["subset"] = subset
    return out


def _new_preprocessor(cfg: dict) -> Preprocessor:
    return Preprocessor(cfg["condition_clusters"][cfg["subset"]], cfg["constant_std_threshold"], cfg["seed"])


def _prediction_frame(meta: pd.DataFrame, y_true, y_true_uncapped, y_pred_raw, cap: float) -> pd.DataFrame:
    """The standard prediction table: unit_id, cycle, y_true (capped), y_true_uncapped, y_pred_raw, y_pred (clipped)."""
    return pd.DataFrame({
        "unit_id": meta["unit_id"].to_numpy(), "cycle": meta["cycle"].to_numpy(),
        "y_true": y_true, "y_true_uncapped": y_true_uncapped,
        "y_pred_raw": y_pred_raw, "y_pred": np.clip(y_pred_raw, 0.0, cap)})


def _split_pools(subset: str, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the training data and split it by engine into (cv_pool frame, val_pool frame, cv ids, val ids)."""
    train = data_loader.load_train(subset)
    cv_ids, val_ids = data_loader.split_engines(train["unit_id"].unique(), cfg["val_fraction"], cfg["seed"])
    return train[train["unit_id"].isin(cv_ids)], train[train["unit_id"].isin(val_ids)], cv_ids, val_ids


def _library_versions(include_torch: bool) -> dict:
    versions = {"python": platform.python_version()}
    for name in ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "PyYAML"] + (["torch"] if include_torch else []):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _json_clean(value):
    """Make a value JSON-safe: numpy types to Python, NaN and infinity to null."""
    if isinstance(value, dict):
        return {key: _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


# ---------------------------------------------------------------- one fit on one split
def fit_fold(train_raw: pd.DataFrame, val_raw: pd.DataFrame, model_name: str, cfg: dict, *,
             early_stopping: bool = False, n_estimators: int | None = None, n_epochs: int | None = None,
             early_stop_cuts: pd.DataFrame | None = None) -> dict:
    """Fit a FRESH Preprocessor and FRESH model on train_raw only, then predict every window of val_raw.

    Both frames must hold complete run-to-failure engines (labels come from each engine's last cycle).
    With early_stopping, the evaluation set is ONLY the validation windows at the (unit_id, cycle) pairs in
    early_stop_cuts; asking for early stopping without cuts is an error (it would otherwise tempt us to stop
    against a fold's own held-out windows). n_estimators applies to XGBoost, n_epochs to deep models.
    Returns preprocessor, model, y_true (capped), y_true_uncapped, y_pred_raw (unclipped), meta_val,
    best_n_estimators (XGBoost with early stopping), best_epochs (deep), feature_cols, feature_names.
    """
    deep = _is_deep(model_name)
    if deep and model_name != config.deep_model_name(cfg):
        raise ValueError(f"{model_name!r} does not match the configured deep model {config.deep_model_name(cfg)!r}.")
    if early_stopping and (early_stop_cuts is None or len(early_stop_cuts) == 0):
        raise ValueError("early_stopping needs early_stop_cuts: the validation cut points that form the evaluation set.")
    cap, window = cfg["rul_cap"], cfg["window_size"]
    feature_set = cfg.get("feature_set", "v1")
    train = data_loader.add_rul(train_raw, cap)
    val = data_loader.add_uncapped_rul(data_loader.add_rul(val_raw, cap))

    pre = _new_preprocessor(cfg).fit(train)  # statistics come from THIS split's training engines only
    cols = pre.selected_sensors_
    x_train, y_train, _, names = features.build_dataset(pre.transform(train), cols, window, flat=not deep, feature_set=feature_set)
    x_val, y_val, meta_val, _ = features.build_dataset(pre.transform(val), cols, window, flat=not deep, feature_set=feature_set)
    uncapped = meta_val.merge(val[["unit_id", "cycle", "rul_uncapped"]], on=["unit_id", "cycle"], how="left")

    x_stop = y_stop = None
    if early_stopping:
        rows = features.rows_at_cuts(meta_val.assign(row=np.arange(len(meta_val))), early_stop_cuts)["row"].to_numpy()
        if len(rows) == 0:
            raise ValueError("None of early_stop_cuts matches a window of the validation engines.")
        x_stop, y_stop = x_val[rows], y_val[rows]

    best_trees = best_epochs = None
    if deep:
        model = DeepRegressor(cfg).fit(x_train, y_train, x_stop, y_stop, n_epochs=n_epochs)
        best_epochs = model.best_epochs
    else:
        model = models.get_model(model_name, cfg, early_stopping=early_stopping, n_estimators=n_estimators)
        best_trees = models.fit_model(model, x_train, y_train, x_stop, y_stop)
    return {"preprocessor": pre, "model": model, "y_true": y_val,
            "y_true_uncapped": uncapped["rul_uncapped"].to_numpy(), "y_pred_raw": model.predict(x_val),
            "meta_val": meta_val, "best_n_estimators": best_trees, "best_epochs": best_epochs,
            "feature_cols": cols, "feature_names": names}


# ---------------------------------------------------------------- stage 1: selection on the validation pool
def select_on_validation_pool(subset: str, model_name: str, cfg: dict) -> dict:
    """Fit on cv_pool, early-stop on validation CUT windows, and score the validation pool two ways.

    val_cut metrics (primary) use the cut windows; val_window metrics (secondary) use every window.
    Both use capped truth and clipped predictions. Both are OPTIMISTIC (see OPTIMISTIC_NOTE).
    """
    cfg = _with_subset(subset, cfg)
    cv_df, val_df, cv_ids, val_ids = _split_pools(subset, cfg)
    val_cuts = features.sample_cut_points(val_df, cfg["val_cuts_per_engine"], cfg["cut_min_history"], cfg["seed"])
    stops = model_name == "xgboost" or _is_deep(model_name)
    fold = fit_fold(cv_df, val_df, model_name, cfg, early_stopping=stops, early_stop_cuts=val_cuts)
    window_df = _prediction_frame(fold["meta_val"], fold["y_true"], fold["y_true_uncapped"],
                                  fold["y_pred_raw"], cfg["rul_cap"])
    cut_df = features.rows_at_cuts(window_df, val_cuts)
    return {"best_n_estimators": fold["best_n_estimators"], "best_epochs": fold["best_epochs"],
            "val_cut_metrics": metrics.evaluate_all(cut_df["y_true"], cut_df["y_pred"]),
            "val_window_metrics": metrics.evaluate_all(window_df["y_true"], window_df["y_pred"]),
            "val_window_df": window_df, "val_cut_df": cut_df,
            "n_cv_pool_engines": len(cv_ids), "n_val_pool_engines": len(val_ids)}


# ---------------------------------------------------------------- stage 2: cross-validation inside cv_pool
def run_cv(subset: str, model_name: str, cfg: dict, n_estimators: int | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """GroupKFold (groups = unit_id) WITHIN cv_pool; classical models only. val_pool is never touched.

    Every fold gets a fresh Preprocessor fitted on that fold's training engines only, and a model with
    fixed hyperparameters (no early stopping). Returns (cv_summary, oof_window_df, oof_cut_df). OOF
    predictions exist only for cv_pool engines. Fold spread is the sample std (ddof=1) over folds.
    """
    if _is_deep(model_name):
        raise ValueError("Deep models are not cross-validated (cost); evaluate them on the validation pool and test set.")
    cfg = _with_subset(subset, cfg)
    if model_name == "xgboost" and n_estimators is None:
        logger.warning("XGBoost CV without a tree count: using the config upper limit of %d trees.", cfg["xgboost"]["n_estimators"])
    cv_df, _, cv_ids, _ = _split_pools(subset, cfg)
    if len(cv_ids) < cfg["cv_folds"]:
        raise ValueError(f"cv_folds={cfg['cv_folds']} but cv_pool has only {len(cv_ids)} engines.")
    cuts = features.sample_cut_points(cv_df, cfg["cuts_per_engine"], cfg["cut_min_history"], cfg["seed"])

    window_parts, cut_parts, window_rmse, cut_rmse = [], [], [], []
    for fold_no, (train_idx, held_idx) in enumerate(GroupKFold(n_splits=cfg["cv_folds"]).split(cv_df, groups=cv_df["unit_id"])):
        fold = fit_fold(cv_df.iloc[train_idx], cv_df.iloc[held_idx], model_name, cfg, n_estimators=n_estimators)
        windows = _prediction_frame(fold["meta_val"], fold["y_true"], fold["y_true_uncapped"], fold["y_pred_raw"], cfg["rul_cap"])
        cut_rows = features.rows_at_cuts(windows, cuts)
        window_parts.append(windows)
        cut_parts.append(cut_rows)
        window_rmse.append(metrics.rmse(windows["y_true"], windows["y_pred"]))
        cut_rmse.append(metrics.rmse(cut_rows["y_true"], cut_rows["y_pred"]))
        logger.info("  %s fold %d/%d: window RMSE %.2f, cut RMSE %.2f", model_name, fold_no + 1, cfg["cv_folds"], window_rmse[-1], cut_rmse[-1])

    order = ["unit_id", "cycle"]
    summary = {"cv_window_rmse_mean": float(np.mean(window_rmse)), "cv_window_rmse_std": float(np.std(window_rmse, ddof=1)),
               "cv_cut_rmse_mean": float(np.mean(cut_rmse)), "cv_cut_rmse_std": float(np.std(cut_rmse, ddof=1)),
               "cv_window_rmse_folds": window_rmse, "cv_cut_rmse_folds": cut_rmse, "n_folds": cfg["cv_folds"],
               "oof_note": "out-of-fold predictions exist only for cv_pool engines, never for val_pool engines"}
    return (summary, pd.concat(window_parts).sort_values(order).reset_index(drop=True),
            pd.concat(cut_parts).sort_values(order).reset_index(drop=True))


# ---------------------------------------------------------------- stage 3: final fit on all training engines
def train_final(subset: str, model_name: str, cfg: dict, n_estimators: int | None = None, *,
                n_epochs: int | None = None, models_dir: Path | None = None) -> Path:
    """Fresh Preprocessor on ALL official training engines (cv_pool + val_pool), then retrain and save.

    n_estimators is the XGBoost tree count and n_epochs the deep epoch count found during selection.
    Caveat: this model trains on more engines than the selection model, so those counts are approximate.
    """
    cfg = _with_subset(subset, cfg)
    deep = _is_deep(model_name)
    train = data_loader.add_rul(data_loader.load_train(subset), cfg["rul_cap"])
    pre = _new_preprocessor(cfg).fit(train)
    feature_set = cfg.get("feature_set", "v1")
    x, y, _, names = features.build_dataset(pre.transform(train), pre.selected_sensors_, cfg["window_size"],
                                            flat=not deep, feature_set=feature_set)
    if deep:
        model = DeepRegressor(cfg).fit(x, y, n_epochs=n_epochs)
        trained = model.best_epochs
    else:
        model = models.get_model(model_name, cfg, n_estimators=n_estimators)
        models.fit_model(model, x, y)
        trained = (n_estimators or cfg["xgboost"]["n_estimators"]) if model_name == "xgboost" else None
    artifact = {"model": model, "preprocessor": pre, "feature_cols": pre.selected_sensors_, "feature_names": names,
                "window_size": cfg["window_size"], "rul_cap": cfg["rul_cap"], "subset": subset,
                "model_name": model_name, "deep": deep, "flat": not deep, "feature_set": feature_set,
                "trained_n_estimators_or_epochs": trained, "versions": _library_versions(deep)}
    target_dir = models_dir or config.MODELS_DIR
    path = target_dir / subset / f"{model_name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


# ---------------------------------------------------------------- optional tuning (rule R7)
def _apply_params(cfg: dict, model_name: str, params: dict) -> dict:
    """A copy of cfg with the model's hyperparameters replaced by params."""
    tuned = copy.deepcopy(cfg)
    tuned[model_name].update(params)
    return tuned


def _candidate_params(grid: dict, n_iter: int, seed: int) -> list[dict]:
    """Every grid combination, or a seeded random sample of n_iter of them when the grid is larger."""
    names = sorted(grid)
    combos = [dict(zip(names, values)) for values in itertools.product(*(grid[name] for name in names))]
    if len(combos) <= n_iter:
        return combos
    chosen = np.random.default_rng(seed).choice(len(combos), size=n_iter, replace=False)
    return [combos[i] for i in sorted(chosen)]


def tune_model(subset: str, model_name: str, cfg: dict) -> tuple[dict, dict]:
    """Seeded random search scored on validation-cut RMSE with a single engine-level split (never on CV folds).

    Returns (best_params, cfg with those params applied). Nested CV is out of scope, so the winning
    validation score is optimistic. xgboost n_estimators is not searched: early stopping chooses it.
    """
    grid = cfg["tuning"]["grid"].get(model_name)
    if not grid:
        return {}, cfg
    best_rmse, best_params = float("inf"), {}
    for params in _candidate_params(grid, cfg["tuning"]["n_iter"], cfg["seed"]):
        rmse = select_on_validation_pool(subset, model_name, _apply_params(cfg, model_name, params))["val_cut_metrics"]["rmse"]
        logger.info("  tuning %s %s -> val-cut RMSE %.2f", model_name, params, rmse)
        if rmse < best_rmse:
            best_rmse, best_params = rmse, params
    return best_params, _apply_params(cfg, model_name, best_params)


# ---------------------------------------------------------------- one model, all stages, all files
def _write_csv(frame: pd.DataFrame, name: str, subset: str, model_name: str) -> None:
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.METRICS_DIR / f"{name}_{subset}_{model_name}.csv", index=False)


def _write_json(payload: dict, name: str, subset: str, model_name: str) -> None:
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_clean(payload), indent=2)
    (config.METRICS_DIR / f"{name}_{subset}_{model_name}.json").write_text(text, encoding="utf-8")


def train_model(subset: str, model_name: str, cfg: dict) -> dict:
    """select -> CV (classical only) -> final for one model; writes every per-model file; returns the summary."""
    deep = _is_deep(model_name)
    best_params: dict = {}
    if cfg["tuning"]["enabled"] and not deep:
        best_params, cfg = tune_model(subset, model_name, cfg)
    selected = select_on_validation_pool(subset, model_name, cfg)
    _write_csv(selected["val_window_df"], "val_window", subset, model_name)
    _write_csv(selected["val_cut_df"], "val_cut", subset, model_name)
    summary = {"model": model_name, "subset": subset, "val_metrics_note": OPTIMISTIC_NOTE,
               "val_cut_rmse": selected["val_cut_metrics"]["rmse"], "val_window_rmse": selected["val_window_metrics"]["rmse"],
               "val_cut_metrics": selected["val_cut_metrics"], "val_window_metrics": selected["val_window_metrics"],
               "best_n_estimators": selected["best_n_estimators"], "best_epochs": selected["best_epochs"],
               "n_cv_pool_engines": selected["n_cv_pool_engines"], "n_val_pool_engines": selected["n_val_pool_engines"],
               "best_params": best_params}
    if deep:
        logger.info("  %s is not cross-validated (cost): evaluated on the validation pool and the test set only.", model_name)
        summary.update({key: None for key in CV_KEYS})
    else:
        cv_summary, oof_window, oof_cut = run_cv(subset, model_name, cfg, n_estimators=selected["best_n_estimators"])
        summary.update(cv_summary)
        _write_csv(oof_window, "oof_window", subset, model_name)
        _write_csv(oof_cut, "oof_cut", subset, model_name)
    path = train_final(subset, model_name, cfg, n_estimators=selected["best_n_estimators"], n_epochs=selected["best_epochs"])
    _write_json(summary, "cv_summary", subset, model_name)
    _write_json({"seed": cfg["seed"], "subset": subset, "model": model_name, "tuned_params": best_params,
                 "versions": _library_versions(deep), "config": cfg}, "run_metadata", subset, model_name)
    logger.info("  saved %s; val-cut RMSE %.2f (optimistic)", path, summary["val_cut_rmse"])
    return summary


def main() -> None:
    """Train every configured model (plus reference models and the optional deep model), then show the ranking."""
    cfg = config.load_config()
    config.set_seed(cfg["seed"])
    subset = cfg["subset"]
    names = list(cfg["models"]) + [m for m in cfg["reference_models"] if m not in cfg["models"]]
    if cfg["deep"]["enabled"]:
        reason = deep_skip_reason(cfg)
        if reason:
            logger.warning("Skipping the deep model: %s", reason)
        else:
            names.append(config.deep_model_name(cfg))
    try:
        for name in names:
            logger.info("=== %s on %s ===", name, subset)
            train_model(subset, name, cfg)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    logger.info("Ranking by the predeclared rule (validation-cut RMSE is optimistic: those cuts also drove early stopping):\n%s",
                selection.rank_models(subset, cfg).to_string(index=False))
    logger.info("Default model: %s. %s", selection.default_model_name(subset, cfg), selection.default_model_reason(subset, cfg))
    logger.info("Caveats: OOF predictions exist only for cv_pool engines; the final model trains on more engines than "
                "the selection model, so tree counts are approximate; window-level CV differs from the test protocol, "
                "which is why cut-based views exist; with a small validation pool the cut-based RMSE is noisy.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
