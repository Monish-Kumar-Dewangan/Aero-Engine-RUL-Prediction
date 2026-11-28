"""Investigation and mitigation of late-prediction bias on FD001.

Addresses the safety-critical asymmetry in RUL prediction:
  - Late prediction (y_pred > y_true): engine fails sooner than expected (hazardous).
  - Early prediction (y_pred < y_true): conservative maintenance trigger (safe).

Evaluates on training data only (validation cuts and CV OOF):
  1. Baseline Random Forest (shows ~66% late predictions)
  2. Baseline XGBoost (squared error)
  3. XGBoost with asymmetric objective (penalizing y_pred > y_true with weight w_late > 1.0)
  4. Bias correction shift delta learned strictly from CV OOF residuals:
     - delta_mean: mean OOF residual
     - delta_nasa: scalar shift minimizing CV OOF NASA score

Outputs saved to reports/extra/late_prediction_study_FD001.csv.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
import xgboost as xgb  # noqa: E402

from src import config, data_loader, features, metrics, train  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_prediction_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute safety-critical prediction diagnostics: late share, NASA score, near-failure MAE, RMSE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    d = y_pred - y_true

    late_mask = d > 0
    late_share = float(np.mean(late_mask) * 100.0)
    mean_late_error = float(np.mean(d[late_mask])) if late_mask.any() else 0.0

    scores = metrics.evaluate_all(y_true, y_pred)

    near_mask = y_true <= 30
    near_mae = float(metrics.mae(y_true[near_mask], y_pred[near_mask])) if near_mask.any() else np.nan

    return {
        "rmse": round(scores["rmse"], 3),
        "mae": round(scores["mae"], 3),
        "late_share_pct": round(late_share, 1),
        "mean_late_error": round(mean_late_error, 2),
        "nasa_score_mean": round(scores["nasa_score_mean"], 3),
        "near_failure_mae": round(near_mae, 3),
    }


def make_asymmetric_objective(w_late: float = 2.0):
    """Custom squared-error objective with higher penalty for positive errors (late predictions)."""
    def obj(y_true, y_pred):
        d = y_pred - y_true
        grad = np.where(d > 0, w_late * d, d)
        hess = np.where(d > 0, w_late, 1.0)
        return grad, hess
    return obj


def fit_asymmetric_xgboost(cv_df: pd.DataFrame, val_df: pd.DataFrame,
                           val_cuts: pd.DataFrame, cfg: dict, w_late: float = 2.0) -> dict:
    """Train XGBoost with asymmetric objective on cv_pool, evaluate on val_pool cuts."""
    cap, window = cfg["rul_cap"], cfg["window_size"]
    train_df = data_loader.add_rul(cv_df, cap)
    val_data = data_loader.add_uncapped_rul(data_loader.add_rul(val_df, cap))

    pre = Preprocessor(cfg["condition_clusters"][cfg["subset"]], cfg["constant_std_threshold"], cfg["seed"]).fit(train_df)
    cols = pre.selected_sensors_
    feat_set = cfg.get("feature_set", "v1")

    x_train, y_train, _, _ = features.build_dataset(pre.transform(train_df), cols, window, flat=True, feature_set=feat_set)
    x_val, y_val, meta_val, _ = features.build_dataset(pre.transform(val_data), cols, window, flat=True, feature_set=feat_set)

    # Cut rows for evaluation
    cut_rows = features.rows_at_cuts(meta_val.assign(row=np.arange(len(meta_val))), val_cuts)["row"].to_numpy()
    x_val_cuts = x_val[cut_rows]
    y_val_cuts = y_val[cut_rows]

    # Model
    model = xgb.XGBRegressor(
        objective=make_asymmetric_objective(w_late),
        n_estimators=300,
        learning_rate=cfg["xgboost"]["learning_rate"],
        max_depth=cfg["xgboost"]["max_depth"],
        subsample=cfg["xgboost"]["subsample"],
        colsample_bytree=cfg["xgboost"]["colsample_bytree"],
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    preds_raw = model.predict(x_val_cuts)
    preds_clipped = np.clip(preds_raw, 0.0, cap)

    return compute_prediction_diagnostics(y_val_cuts, preds_clipped)


def learn_oof_bias_corrections(subset: str, model_name: str, cfg: dict) -> tuple[float, float, dict]:
    """Run 5-fold CV on cv_pool only to learn delta_mean and delta_nasa from OOF cut residuals."""
    val_res = train.select_on_validation_pool(subset, model_name, cfg)
    best_trees = val_res["best_n_estimators"]

    cv_summary, _, oof_cut_df = train.run_cv(subset, model_name, cfg, n_estimators=best_trees)
    y_true_oof = oof_cut_df["y_true"].to_numpy()
    y_pred_oof = oof_cut_df["y_pred"].to_numpy()
    d_oof = y_pred_oof - y_true_oof

    # 1. Mean positive bias
    delta_mean = max(0.0, float(np.mean(d_oof)))

    # 2. Optimal shift minimizing CV OOF NASA score
    def nasa_loss(delta):
        shifted = np.clip(y_pred_oof - delta, 0.0, cfg["rul_cap"])
        return float(metrics.nasa_score_mean(y_true_oof, shifted))

    opt = minimize_scalar(nasa_loss, bounds=(0.0, 20.0), method="bounded")
    delta_nasa = float(opt.x)

    return delta_mean, delta_nasa, cv_summary


def run_late_prediction_study(subset: str = "FD001",
                              output_path: Path | None = None) -> pd.DataFrame:
    """Run late prediction comparison on FD001 validation cuts."""
    base_cfg = config.load_config()
    base_cfg["subset"] = subset
    cap = base_cfg["rul_cap"]

    cv_df, val_df, _, _ = train._split_pools(subset, base_cfg)
    val_cuts = features.sample_cut_points(val_df, base_cfg["val_cuts_per_engine"],
                                          base_cfg["cut_min_history"], base_cfg["seed"])

    records = []

    # 1. Random Forest baseline
    logger.info("Evaluating baseline Random Forest...")
    rf_val = train.select_on_validation_pool(subset, "random_forest", base_cfg)
    rf_cuts = rf_val["val_cut_df"]
    rf_diag = compute_prediction_diagnostics(rf_cuts["y_true"], rf_cuts["y_pred"])
    records.append({
        "method": "Random Forest (baseline)",
        "approach": "standard_mse",
        "parameter": "default",
        **rf_diag,
    })

    # 2. XGBoost baseline
    logger.info("Evaluating baseline XGBoost...")
    xgb_val = train.select_on_validation_pool(subset, "xgboost", base_cfg)
    xgb_cuts = xgb_val["val_cut_df"]
    xgb_diag = compute_prediction_diagnostics(xgb_cuts["y_true"], xgb_cuts["y_pred"])
    records.append({
        "method": "XGBoost (baseline)",
        "approach": "standard_mse",
        "parameter": "default",
        **xgb_diag,
    })

    # 3. XGBoost asymmetric objective
    for w_late in [1.5, 2.0, 3.0]:
        logger.info("Evaluating XGBoost asymmetric objective (w_late=%.1f)...", w_late)
        asym_diag = fit_asymmetric_xgboost(cv_df, val_df, val_cuts, base_cfg, w_late=w_late)
        records.append({
            "method": f"XGBoost Asymmetric (w={w_late})",
            "approach": "asymmetric_loss",
            "parameter": f"w_late={w_late}",
            **asym_diag,
        })

    # 4. CV OOF Bias correction on XGBoost
    logger.info("Learning CV OOF bias correction deltas for XGBoost...")
    delta_mean, delta_nasa, _ = learn_oof_bias_corrections(subset, "xgboost", base_cfg)
    logger.info("Learned delta_mean=%.2f, delta_nasa=%.2f from CV OOF cuts.", delta_mean, delta_nasa)

    # Apply delta_mean to val_cuts
    xgb_mean_pred = np.clip(xgb_cuts["y_pred"] - delta_mean, 0.0, cap)
    xgb_mean_diag = compute_prediction_diagnostics(xgb_cuts["y_true"], xgb_mean_pred)
    records.append({
        "method": "XGBoost + CV OOF Mean Shift",
        "approach": "cv_oof_bias_correction",
        "parameter": f"delta={delta_mean:.2f}",
        **xgb_mean_diag,
    })

    # Apply delta_nasa to val_cuts
    xgb_nasa_pred = np.clip(xgb_cuts["y_pred"] - delta_nasa, 0.0, cap)
    xgb_nasa_diag = compute_prediction_diagnostics(xgb_cuts["y_true"], xgb_nasa_pred)
    records.append({
        "method": "XGBoost + CV OOF NASA Shift",
        "approach": "cv_oof_bias_correction",
        "parameter": f"delta={delta_nasa:.2f}",
        **xgb_nasa_diag,
    })

    df = pd.DataFrame(records)

    if output_path is None:
        output_path = config.PROJECT_ROOT / "reports" / "extra" / f"late_prediction_study_{subset}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved late prediction study results to %s", output_path)

    return df


def print_markdown_summary(df: pd.DataFrame) -> None:
    """Print readable markdown table comparing late-prediction mitigation methods."""
    print("\n# LATE-PREDICTION MITIGATION STUDY (FD001 Validation Cuts Only)\n")
    cols = ["method", "approach", "parameter", "late_share_pct", "mean_late_error",
            "nasa_score_mean", "near_failure_mae", "rmse"]
    print(df[cols].to_markdown(index=False))
    print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run late prediction mitigation study on training engines.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    results_df = run_late_prediction_study(subset=args.subset, output_path=args.output)
    print_markdown_summary(results_df)
