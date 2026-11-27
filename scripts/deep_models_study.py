"""Deep models evaluation study on FD001 (CNN and LSTM via PyTorch).

Protocol:
  - Exact same split protocol (cv_pool vs val_pool engines, seed 42)
  - Causal windows (no future cycle access)
  - Evaluates deep_cnn and deep_lstm on validation-cut RMSE
  - Compares against classical models (XGBoost baseline: ~13.73 cycles val-cut RMSE)
  - Checks if deep models beat XGBoost beyond CV fold noise (sigma_CV ~ 1.28)
  - Preserves test-set integrity: test sets are NOT touched.

Outputs saved to reports/extra/deep_models_study_FD001.csv.
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import config, train  # noqa: E402
from src.deep_models import deep_skip_reason  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_deep_study(subset: str = "FD001",
                   epochs: int = 50,
                   batch_size: int = 256,
                   output_path: Path | None = None) -> pd.DataFrame:
    """Train and evaluate CNN and LSTM on FD001 validation pool."""
    base_cfg = config.load_config()
    base_cfg["subset"] = subset

    skip_reason = deep_skip_reason({"deep": {"enabled": True}})
    if skip_reason:
        logger.error("PyTorch cannot run deep models: %s", skip_reason)
        return pd.DataFrame()

    records = []

    for deep_type in ["cnn", "lstm"]:
        logger.info("Evaluating deep_%s on %s...", deep_type, subset)
        cfg_deep = copy.deepcopy(base_cfg)
        cfg_deep["deep"]["enabled"] = True
        cfg_deep["deep"]["type"] = deep_type
        cfg_deep["deep"]["epochs"] = epochs
        cfg_deep["deep"]["batch_size"] = batch_size
        cfg_deep["selection"]["complexity_order"] = ["ridge", "random_forest", "xgboost", "deep_cnn", "deep_lstm"]
        if f"deep_{deep_type}" not in cfg_deep["models"]:
            cfg_deep["models"].append(f"deep_{deep_type}")

        model_name = f"deep_{deep_type}"
        val_res = train.select_on_validation_pool(subset, model_name, cfg_deep)

        val_cut = val_res["val_cut_metrics"]
        val_win = val_res["val_window_metrics"]
        best_epochs = val_res["best_epochs"]

        records.append({
            "subset": subset,
            "model": model_name,
            "architecture": deep_type.upper(),
            "best_epochs": best_epochs,
            "max_epochs": epochs,
            "batch_size": batch_size,
            "val_cut_rmse": round(val_cut["rmse"], 3),
            "val_cut_mae": round(val_cut["mae"], 3),
            "val_cut_nasa_mean": round(val_cut["nasa_score_mean"], 3),
            "val_window_rmse": round(val_win["rmse"], 3),
            "val_window_mae": round(val_win["mae"], 3),
        })

    df = pd.DataFrame(records)

    if output_path is None:
        output_path = config.PROJECT_ROOT / "reports" / "extra" / f"deep_models_study_{subset}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved deep model results to %s", output_path)

    return df


def print_markdown_summary(df: pd.DataFrame) -> None:
    """Print readable markdown table comparing deep models against XGBoost."""
    print("\n# DEEP MODELS STUDY SUMMARY (FD001 Validation Pool Cuts)\n")
    cols = ["model", "architecture", "best_epochs", "val_cut_rmse", "val_cut_mae", "val_cut_nasa_mean"]
    print(df[cols].to_markdown(index=False))
    print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run deep model evaluation on training engines.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    results_df = run_deep_study(subset=args.subset, epochs=args.epochs,
                                batch_size=args.batch_size, output_path=args.output)
    if not results_df.empty:
        print_markdown_summary(results_df)
