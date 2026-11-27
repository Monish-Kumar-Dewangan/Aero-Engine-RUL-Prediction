"""Hyperparameter tuning study for Random Forest and XGBoost on FD001.

Evaluates the existing tuning block in config.yaml:
  - n_iter: 20
  - scored on validation-cut RMSE only
  - fixed seed (42)

Reports default vs tuned on:
  - val-cut RMSE (optimistic selection metric)
  - CV OOF cut RMSE mean +- std
Determines whether tuning improvements exceed CV fold noise (sigma_CV).
Outputs saved to reports/extra/hyperparameter_tuning_FD001.csv.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import config, metrics, train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model_params(subset: str, model_name: str, cfg: dict) -> dict:
    """Evaluate one model configuration on validation-cut and CV OOF."""
    val_res = train.select_on_validation_pool(subset, model_name, cfg)
    val_cut_rmse = val_res["val_cut_metrics"]["rmse"]
    best_n_estimators = val_res["best_n_estimators"]

    cv_summary, _, oof_cut_df = train.run_cv(subset, model_name, cfg, n_estimators=best_n_estimators)
    cv_cut_rmse_mean = cv_summary["cv_cut_rmse_mean"]
    cv_cut_rmse_std = cv_summary["cv_cut_rmse_std"]
    cv_oof_rmse = metrics.rmse(oof_cut_df["y_true"], oof_cut_df["y_pred"])

    return {
        "val_cut_rmse": round(val_cut_rmse, 3),
        "cv_cut_rmse_mean": round(cv_cut_rmse_mean, 3),
        "cv_cut_rmse_std": round(cv_cut_rmse_std, 3),
        "cv_oof_rmse": round(cv_oof_rmse, 3),
        "best_n_estimators": best_n_estimators,
    }


def run_tuning_study(subset: str = "FD001",
                     models: list[str] | None = None,
                     output_path: Path | None = None) -> pd.DataFrame:
    """Run default vs tuned evaluation for specified models."""
    if models is None:
        models = ["random_forest", "xgboost"]

    base_cfg = config.load_config()
    base_cfg["subset"] = subset
    base_cfg["tuning"]["enabled"] = True
    base_cfg["tuning"]["n_iter"] = 20

    records = []

    for model in models:
        logger.info("Evaluating default %s...", model)
        default_res = evaluate_model_params(subset, model, base_cfg)

        logger.info("Running tuning for %s (n_iter=%d)...", model, base_cfg["tuning"]["n_iter"])
        best_params, tuned_cfg = train.tune_model(subset, model, base_cfg)
        logger.info("Best params for %s: %s", model, best_params)

        logger.info("Evaluating tuned %s...", model)
        tuned_res = evaluate_model_params(subset, model, tuned_cfg)

        val_diff = tuned_res["val_cut_rmse"] - default_res["val_cut_rmse"]
        cv_diff = tuned_res["cv_cut_rmse_mean"] - default_res["cv_cut_rmse_mean"]
        cv_noise = default_res["cv_cut_rmse_std"]
        better_than_noise = cv_diff < -cv_noise

        records.append({
            "subset": subset,
            "model": model,
            "variant": "default",
            "params": str({k: base_cfg[model][k] for k in base_cfg["tuning"]["grid"].get(model, {})}),
            **default_res,
            "val_diff_vs_default": 0.0,
            "cv_diff_vs_default": 0.0,
            "beats_cv_noise": False,
        })

        records.append({
            "subset": subset,
            "model": model,
            "variant": "tuned",
            "params": str(best_params),
            **tuned_res,
            "val_diff_vs_default": round(val_diff, 3),
            "cv_diff_vs_default": round(cv_diff, 3),
            "beats_cv_noise": better_than_noise,
        })

    df = pd.DataFrame(records)

    if output_path is None:
        output_path = config.PROJECT_ROOT / "reports" / "extra" / f"hyperparameter_tuning_{subset}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved hyperparameter tuning results to %s", output_path)

    return df


def print_markdown_summary(df: pd.DataFrame) -> None:
    """Print readable markdown table comparing default vs tuned."""
    print("\n# HYPERPARAMETER TUNING SUMMARY (FD001 Training Engines Only)\n")
    cols = ["model", "variant", "params", "val_cut_rmse", "val_diff_vs_default",
            "cv_cut_rmse_mean", "cv_cut_rmse_std", "cv_diff_vs_default", "beats_cv_noise"]
    print(df[cols].to_markdown(index=False))
    print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hyperparameter tuning study on training engines.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS))
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    res_df = run_tuning_study(subset=args.subset, models=args.models, output_path=args.output)
    print_markdown_summary(res_df)
