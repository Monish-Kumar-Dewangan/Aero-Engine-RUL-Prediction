"""Evaluation: the ONLY module that reads the official test set (rule R4), plus the model comparison table.

Test protocol (R5, R6): every test engine contributes ONE sample, the LAST window of its truncated history.
The truth comes from RUL_FDxxx, paired with engines by data_loader.align_test_rul.
  Protocol A (primary):   truth = min(RUL file value, rul_cap); predictions clipped to [0, rul_cap].
  Protocol B (secondary): truth = the uncapped RUL file value; predictions still clipped.
Test results are REPORTED for every model but never used to rank models or pick the default (R10).
Predictions come from src.predict, so this file holds no preprocessing or feature code.

Evaluation units are never mixed in one number: test_last_window (one sample per engine), val_cut and
cv_oof_cut (several simulated truncation points per engine), val_window and cv_oof_window (every window).
nasa_score_sum grows with the sample count, so compare ACROSS units only with nasa_score_mean.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data_loader, metrics, predict

logger = logging.getLogger(__name__)

TABLE_COLUMNS = ["model", "eval_unit", "protocol", "n_samples", "mae", "rmse", "r2",
                 "nasa_score_sum", "nasa_score_mean", "n_true_rul_above_cap"]
TEST_PREDICTION_COLUMNS = ["unit_id", "rul_true_uncapped", "rul_true_capped", "rul_pred_raw", "rul_pred"]
PREDICTION_FILE_COLUMNS = ("y_true", "y_true_uncapped", "y_pred")  # needed from val_* and oof_* files
# (eval_unit in the table, file prefix written by train.py), in display order
SAVED_UNITS = (("val_cut", "val_cut"), ("val_window", "val_window"),
               ("cv_oof_cut", "oof_cut"), ("cv_oof_window", "oof_window"))


def _file(prefix: str, subset: str, model_name: str, metrics_dir: Path | None = None):
    target = metrics_dir or config.METRICS_DIR
    return target / f"{prefix}_{subset}_{model_name}.csv"


def _metric_row(model_name: str, unit: str, protocol: str, y_true, y_pred, n_above_cap: int) -> dict:
    """One row of the comparison table from true and predicted values."""
    scores = metrics.evaluate_all(y_true, y_pred)
    return {"model": model_name, "eval_unit": unit, "protocol": protocol, "n_samples": scores["n_samples"],
            "mae": scores["mae"], "rmse": scores["rmse"], "r2": scores["r2"],
            "nasa_score_sum": scores["nasa_score_sum"], "nasa_score_mean": scores["nasa_score_mean"],
            "n_true_rul_above_cap": n_above_cap}


# ---------------------------------------------------------------- the official test set
def get_evaluation_set(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Provide official test engines and aligned ground truth for evaluation studies (preserves R4)."""
    raw = data_loader.load_test(subset)
    truth = data_loader.align_test_rul(raw, data_loader.load_test_rul(subset))
    return raw, truth


def evaluate_model(subset: str, model_name: str, cfg: dict, *,
                   models_dir: Path | None = None,
                   metrics_dir: Path | None = None) -> pd.DataFrame:
    """Score one trained model on the last window of every test engine (Protocol A and B).

    Writes test_predictions_{subset}_{model}.csv and metrics_{subset}_{model}.csv to metrics_dir
    (defaults to reports/metrics) and nothing else, so evaluating one model never touches another model's files.
    Returns the two metric rows.
    """
    artifact = predict.load_artifact(subset, model_name, models_dir=models_dir)
    cap = artifact["rul_cap"]
    if cap != cfg["rul_cap"]:
        raise ValueError(f"{model_name} was trained with rul_cap={cap} but config.yaml now says {cfg['rul_cap']}. "
                         "Retrain with `python -m src.train` so the model and the protocol use the same cap.")
    test_df = data_loader.load_test(subset)
    truth = data_loader.align_test_rul(test_df, data_loader.load_test_rul(subset))

    latest = {int(unit_id): predict.predict_latest(artifact, engine, cfg["health_thresholds"])
              for unit_id, engine in test_df.groupby("unit_id")}  # the LAST window of each engine
    predictions = pd.DataFrame({
        "unit_id": truth["unit_id"].astype(int),
        "rul_true_uncapped": truth["rul_true_uncapped"],
        "rul_true_capped": np.minimum(truth["rul_true_uncapped"], cap),
        "rul_pred_raw": [latest[u]["rul_raw"] for u in truth["unit_id"]],
        "rul_pred": [latest[u]["rul_pred"] for u in truth["unit_id"]]})[TEST_PREDICTION_COLUMNS]

    n_above = int((predictions["rul_true_uncapped"] > cap).sum())
    table = pd.DataFrame([
        _metric_row(model_name, "test_last_window", "A", predictions["rul_true_capped"], predictions["rul_pred"], n_above),
        _metric_row(model_name, "test_last_window", "B", predictions["rul_true_uncapped"], predictions["rul_pred"], n_above),
    ], columns=TABLE_COLUMNS)

    target_metrics = metrics_dir or config.METRICS_DIR
    target_metrics.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(_file("test_predictions", subset, model_name, metrics_dir=target_metrics), index=False)
    table.to_csv(_file("metrics", subset, model_name, metrics_dir=target_metrics), index=False)
    logger.info("%s on %s test (%d engines): Protocol A RMSE %.2f, Protocol B RMSE %.2f; %d engines have true RUL above the cap",
                model_name, subset, len(predictions), table.loc[0, "rmse"], table.loc[1, "rmse"], n_above)
    return table


def check_evaluation_complete(subset: str, cfg: dict) -> bool:
    """True when test_predictions_{subset}_{model}.csv exists for EVERY enabled model (reference models excluded)."""
    needed = [m for m in config.enabled_models(cfg) if m not in cfg["reference_models"]]
    missing = [m for m in needed if not _file("test_predictions", subset, m).exists()]
    if missing:
        logger.info("Evaluation of %s is not complete: no test predictions for %s.", subset, ", ".join(missing))
    return not missing


# ---------------------------------------------------------------- the comparison table
def _models_with_files(subset: str) -> set[str]:
    """Model names that have at least one saved metrics or prediction file for this subset."""
    names = set()
    for prefix in ("metrics", *(file_prefix for _, file_prefix in SAVED_UNITS)):
        start = f"{prefix}_{subset}_"
        names.update(path.stem[len(start):] for path in config.METRICS_DIR.glob(f"{start}*.csv"))
    return names


def _read_csv(path, required: tuple[str, ...]) -> pd.DataFrame:
    """Read a saved file and check that it has the columns we need."""
    frame = pd.read_csv(path)
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing column(s): {', '.join(missing)}. Re-create it with `python -m src.train`.")
    return frame


def build_comparison_table(subset: str, cfg: dict | None = None) -> pd.DataFrame:
    """Rebuild reports/metrics/model_comparison_{subset}.csv from every per-model file (idempotent).

    Rows per model: the two test rows (from metrics_*), then val_cut, val_window, cv_oof_cut and cv_oof_window
    (computed from the saved prediction files, protocol 'n/a'). Rows are never carried over between calls.
    Warns when a required model has no files at all. Reports numbers only: it never ranks models.
    """
    cfg = cfg or config.load_config()
    present = _models_with_files(subset)
    order = [m for m in cfg["selection"]["complexity_order"] + list(cfg["reference_models"]) if m in present]
    order += sorted(present - set(order))
    for name in config.REQUIRED_MODELS:
        if name not in present:
            logger.warning("Required model %s has no result files for %s; it is missing from the comparison.", name, subset)

    rows = []
    for name in order:
        test_path = _file("metrics", subset, name)
        if test_path.exists():
            rows.extend(_read_csv(test_path, tuple(TABLE_COLUMNS)).to_dict("records"))
        for unit, prefix in SAVED_UNITS:
            path = _file(prefix, subset, name)
            if path.exists():
                frame = _read_csv(path, PREDICTION_FILE_COLUMNS)
                above = int((frame["y_true_uncapped"] > frame["y_true"]).sum())  # truth was capped there
                rows.append(_metric_row(name, unit, "n/a", frame["y_true"], frame["y_pred"], above))
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    if table.empty:
        logger.warning("No result files found for %s in %s; nothing to compare.", subset, config.METRICS_DIR)
        return table
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.METRICS_DIR / f"model_comparison_{subset}.csv", index=False)
    return table


def read_comparison_table(subset: str) -> pd.DataFrame:
    """Read model_comparison_{subset}.csv back. Use this, not a bare pd.read_csv: pandas turns the text 'n/a'
    (the protocol of the validation and OOF rows) into NaN, which would silently lose the label."""
    path = config.METRICS_DIR / f"model_comparison_{subset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found in {config.METRICS_DIR}. Run `python -m src.evaluate` first.")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def main() -> None:
    """Evaluate every trained model on the test set, then print the comparison table (no winner is named)."""
    cfg = config.load_config()
    subset = cfg["subset"]
    wanted = config.enabled_models(cfg) + [m for m in cfg["reference_models"] if m not in config.enabled_models(cfg)]
    trained = predict.list_available_models(subset)
    for name in wanted:
        if name not in trained:
            logger.warning("No trained artifact for %s on %s; skipping it. Run `python -m src.train`.", name, subset)
    to_run = [name for name in wanted if name in trained]
    if not to_run:
        raise SystemExit(f"No trained models found for {subset}. Run `python -m src.train` first.")
    try:
        for name in to_run:
            evaluate_model(subset, name, cfg)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    table = build_comparison_table(subset, cfg)
    logger.info("Model comparison for %s (Protocol A is primary; units are never mixed):\n%s", subset,
                table.round(3).to_string(index=False))
    logger.info("Reading the table: test results are reported for every model and are NOT used to choose one "
                "(that is src/selection.py's job, on validation data). The test set is small, so differences between "
                "models are noisy. nasa_score_sum grows with n_samples: compare across units with nasa_score_mean only. "
                "If you change code or settings after looking at these numbers, they become optimistic: record the change "
                "in the report section 'Changes made after viewing test results'.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
