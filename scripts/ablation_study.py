"""Controlled ablation study on training data only (validation-cut and CV OOF).

Evaluates:
  1. RUL cap: 100, 125, 150 (compared via Protocol B uncapped RMSE & near-failure MAE)
  2. Window size: 20, 30, 40, 50
  3. Feature set: v1 (90 features, slope included) vs v2 (120 features, no slope, +diff, +ewma, +last_minus_mean)
  4. Combinations of promising configurations.

Output is saved to reports/extra/ablation_study_{subset}.csv.
Test sets are NEVER viewed (rule R2, R9).
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
import sys

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, metrics, train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_config(subset: str, model_name: str, cfg: dict) -> dict:
    """Evaluate one configuration for one model on validation pool and 5-fold CV.

    Returns a dict with val-cut and CV OOF metrics (Protocol A, Protocol B, near-failure MAE).
    """
    # 1. Validation pool selection run
    val_res = train.select_on_validation_pool(subset, model_name, cfg)
    val_cut_df = val_res["val_cut_df"]
    best_n_estimators = val_res["best_n_estimators"]

    val_prot_a_rmse = metrics.rmse(val_cut_df["y_true"], val_cut_df["y_pred"])
    val_prot_b_rmse = metrics.rmse(val_cut_df["y_true_uncapped"], val_cut_df["y_pred"])

    near_val = val_cut_df["y_true_uncapped"] <= 30
    val_near_mae = metrics.mae(val_cut_df.loc[near_val, "y_true_uncapped"],
                               val_cut_df.loc[near_val, "y_pred"]) if near_val.any() else np.nan

    # 2. CV inside cv_pool
    cv_summary, _, oof_cut_df = train.run_cv(subset, model_name, cfg, n_estimators=best_n_estimators)

    cv_prot_a_mean = cv_summary["cv_cut_rmse_mean"]
    cv_prot_a_std = cv_summary["cv_cut_rmse_std"]
    cv_prot_b_rmse = metrics.rmse(oof_cut_df["y_true_uncapped"], oof_cut_df["y_pred"])

    near_cv = oof_cut_df["y_true_uncapped"] <= 30
    cv_near_mae = metrics.mae(oof_cut_df.loc[near_cv, "y_true_uncapped"],
                              oof_cut_df.loc[near_cv, "y_pred"]) if near_cv.any() else np.nan

    # Feature count determination
    feat_set = cfg.get("feature_set", "v1")
    n_features = 14 * (8 if feat_set == "v2" else 6)  # 14 survived sensors in FD001

    return {
        "val_cut_rmse_protA": round(val_prot_a_rmse, 3),
        "val_cut_rmse_protB": round(val_prot_b_rmse, 3),
        "val_near_mae": round(val_near_mae, 3),
        "cv_cut_rmse_mean": round(cv_prot_a_mean, 3),
        "cv_cut_rmse_std": round(cv_prot_a_std, 3),
        "cv_cut_rmse_protB": round(cv_prot_b_rmse, 3),
        "cv_near_mae": round(cv_near_mae, 3),
        "n_features": n_features,
        "best_n_estimators": best_n_estimators,
    }


def run_ablations(subset: str = "FD001",
                  models: list[str] | None = None,
                  output_path: Path | None = None) -> pd.DataFrame:
    """Run all controlled ablations for the specified subset."""
    if models is None:
        models = ["ridge", "random_forest", "xgboost"]

    base_cfg = config.load_config()
    base_cfg["subset"] = subset

    records = []

    # Define ablation experiments
    experiments = []

    # 1. RUL cap ablations (window=30, feat="v1")
    for cap in [100, 125, 150]:
        cfg_mod = copy.deepcopy(base_cfg)
        cfg_mod["rul_cap"] = cap
        cfg_mod["window_size"] = 30
        cfg_mod["feature_set"] = "v1"
        experiments.append(("rul_cap", str(cap), cfg_mod))

    # 2. Window size ablations (cap=125, feat="v1")
    for window in [20, 30, 40, 50]:
        if window == 30:
            continue  # already in cap=125 above
        cfg_mod = copy.deepcopy(base_cfg)
        cfg_mod["rul_cap"] = 125
        cfg_mod["window_size"] = window
        cfg_mod["feature_set"] = "v1"
        experiments.append(("window_size", str(window), cfg_mod))

    # 3. Feature set ablations (cap=125, window=30)
    cfg_mod = copy.deepcopy(base_cfg)
    cfg_mod["rul_cap"] = 125
    cfg_mod["window_size"] = 30
    cfg_mod["feature_set"] = "v2"
    experiments.append(("feature_set", "v2", cfg_mod))

    total = len(experiments) * len(models)
    logger.info("Starting ablation study for %s: %d total evaluations...", subset, total)

    count = 0
    for dim, val, exp_cfg in experiments:
        for model in models:
            count += 1
            logger.info("[%d/%d] Ablation %s=%s, model=%s", count, total, dim, val, model)
            res = evaluate_config(subset, model, exp_cfg)
            record = {
                "subset": subset,
                "dimension": dim,
                "variant": val,
                "model": model,
                "rul_cap": exp_cfg["rul_cap"],
                "window_size": exp_cfg["window_size"],
                "feature_set": exp_cfg.get("feature_set", "v1"),
                **res,
            }
            records.append(record)

    df = pd.DataFrame(records)

    # Re-tag baseline for clarity
    # Baseline is rul_cap=125, window_size=30, feature_set="v1"
    if output_path is None:
        output_path = config.PROJECT_ROOT / "reports" / "extra" / f"ablation_study_{subset}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved ablation results to %s", output_path)

    return df


def print_markdown_summary(df: pd.DataFrame) -> None:
    """Print readable tables comparing each ablation dimension against baseline."""
    print("\n# ABLATION STUDY SUMMARY (FD001 Training Engines Only: Val-cut & CV OOF)\n")

    for dim in ["rul_cap", "window_size", "feature_set"]:
        sub = df[df["dimension"] == dim]
        if sub.empty:
            continue
        print(f"### Ablation: {dim}")
        cols = ["variant", "model", "n_features", "val_cut_rmse_protA", "val_cut_rmse_protB",
                "val_near_mae", "cv_cut_rmse_mean", "cv_cut_rmse_std", "cv_cut_rmse_protB", "cv_near_mae"]
        print(sub[cols].to_markdown(index=False))
        print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run controlled ablation studies on training engines.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS))
    parser.add_argument("--models", nargs="+", default=["ridge", "random_forest", "xgboost"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    results_df = run_ablations(subset=args.subset, models=args.models, output_path=args.output)
    print_markdown_summary(results_df)
