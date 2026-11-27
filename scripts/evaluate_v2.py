"""Train v2 models and score them on official test sets once per subset (Rule R9).

Protocol:
  - Configuration frozen in config_v2.yaml (committed before test scoring).
  - Artifacts saved to models_v2/<subset>/
  - Evaluation outputs saved to reports/extra/v2/
  - All reads of test sets go through src/evaluate.py
  - Appends to reports/test_view_log.md
  - Generates side-by-side v1 vs v2 comparison tables (reporting improvements and regressions).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import config, evaluate, train  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def log_test_view(subset: str, command: str) -> None:
    """Append official test evaluation to reports/test_view_log.md per Rule R2/R9."""
    log_file = config.PROJECT_ROOT / "reports" / "test_view_log.md"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    entry = (
        f"\n### Model Improvement v2 Evaluation: {subset}\n"
        f"- **Timestamp:** {timestamp}\n"
        f"- **Command:** `{command}`\n"
        f"- **Event:** Evaluation of {subset} test set under frozen config_v2.yaml.\n"
        f"- **Configuration:** `config_v2.yaml` (window_size: 40, rul_cap: 125, feature_set: v1).\n"
        f"- **Purpose:** Exploratory evaluation of Model Improvement v2 (Rule R9).\n"
    )
    with log_file.open("a", encoding="utf-8") as f:
        f.write(entry)
    logger.info("Logged test evaluation to %s", log_file)


def train_and_evaluate_v2(subsets: list[str] | None = None,
                          models: list[str] | None = None) -> pd.DataFrame:
    """Train v2 models, evaluate once per subset via src/evaluate.py, and compare with v1."""
    if subsets is None:
        subsets = ["FD001", "FD002", "FD003", "FD004"]
    if models is None:
        models = ["ridge", "random_forest", "xgboost"]

    cfg = config.load_config(config.PROJECT_ROOT / "config_v2.yaml")

    models_v2_dir = config.PROJECT_ROOT / "models_v2"
    metrics_v2_dir = config.PROJECT_ROOT / "reports" / "extra" / "v2"
    metrics_v1_dir = config.PROJECT_ROOT / "reports" / "metrics"

    models_v2_dir.mkdir(parents=True, exist_ok=True)
    metrics_v2_dir.mkdir(parents=True, exist_ok=True)

    comparison_records = []

    for subset in subsets:
        cfg_sub = dict(cfg, subset=subset)
        logger.info("=== Starting v2 training & evaluation for %s ===", subset)

        # 1. Train models for subset
        for model_name in models:
            logger.info("Selecting/training %s v2 for %s...", model_name, subset)
            select_res = train.select_on_validation_pool(subset, model_name, cfg_sub)
            best_trees = select_res["best_n_estimators"]

            model_path = train.train_final(subset, model_name, cfg_sub,
                                           n_estimators=best_trees,
                                           models_dir=models_v2_dir)
            logger.info("Saved v2 model artifact to %s", model_path)

            # 2. Score on official test set via src/evaluate.py
            table = evaluate.evaluate_model(subset, model_name, cfg_sub,
                                            models_dir=models_v2_dir,
                                            metrics_dir=metrics_v2_dir)
            logger.info("Scored %s on %s test via src/evaluate.py", model_name, subset)

            # Extract v2 metrics
            v2_prot_a = table[table["protocol"] == "A"].iloc[0]
            v2_prot_b = table[table["protocol"] == "B"].iloc[0]

            # Load corresponding v1 metrics
            v1_metrics_file = metrics_v1_dir / f"metrics_{subset}_{model_name}.csv"
            if v1_metrics_file.exists():
                v1_table = pd.read_csv(v1_metrics_file)
                v1_prot_a = v1_table[v1_table["protocol"] == "A"].iloc[0]
                v1_prot_b = v1_table[v1_table["protocol"] == "B"].iloc[0]

                comparison_records.append({
                    "subset": subset,
                    "model": model_name,
                    "v1_rmse_protA": round(v1_prot_a["rmse"], 2),
                    "v2_rmse_protA": round(v2_prot_a["rmse"], 2),
                    "diff_rmse_protA": round(v2_prot_a["rmse"] - v1_prot_a["rmse"], 2),
                    "v1_rmse_protB": round(v1_prot_b["rmse"], 2),
                    "v2_rmse_protB": round(v2_prot_b["rmse"], 2),
                    "diff_rmse_protB": round(v2_prot_b["rmse"] - v1_prot_b["rmse"], 2),
                    "v1_nasa_mean": round(v1_prot_a["nasa_score_mean"], 2),
                    "v2_nasa_mean": round(v2_prot_a["nasa_score_mean"], 2),
                    "diff_nasa_mean": round(v2_prot_a["nasa_score_mean"] - v1_prot_a["nasa_score_mean"], 2),
                    "v1_mae": round(v1_prot_a["mae"], 2),
                    "v2_mae": round(v2_prot_a["mae"], 2),
                    "diff_mae": round(v2_prot_a["mae"] - v1_prot_a["mae"], 2),
                })
            else:
                logger.warning("No baseline v1 metrics file found at %s", v1_metrics_file)

        # Log test evaluation for this subset
        log_test_view(subset, f"python scripts/evaluate_v2.py --subset {subset}")

    comp_df = pd.DataFrame(comparison_records)
    csv_path = metrics_v2_dir / "v1_vs_v2_comparison.csv"
    md_path = metrics_v2_dir / "v1_vs_v2_comparison.md"

    comp_df.to_csv(csv_path, index=False)
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Model Comparison: Baseline (v1) vs Upgraded (v2)\n\n")
        f.write("Evaluated on the exact same test engines under Protocol A (capped at 125) and Protocol B.\n")
        f.write("Negative diff indicates improvement (lower error/penalty in v2).\n\n")
        f.write(comp_df.to_markdown(index=False))
        f.write("\n")

    logger.info("Saved v1 vs v2 comparison to %s and %s", csv_path, md_path)
    return comp_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run v2 training and official test evaluation.")
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--models", nargs="+", default=["ridge", "random_forest", "xgboost"])
    args = parser.parse_args()

    results = train_and_evaluate_v2(subsets=args.subsets, models=args.models)
    print("\n# V1 VS V2 COMPARISON TABLE\n")
    print(results.to_markdown(index=False))
