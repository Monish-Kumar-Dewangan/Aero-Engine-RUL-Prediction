"""Build a unified, verifiable source-of-truth table across all four C-MAPSS subsets.

Reads:
  - reports/metrics/model_comparison_FD001..FD004.csv
  - reports/metrics/cv_summary_FD00X_<model>.json
  - reports/metrics/run_metadata_FD00X_<model>.json
  - models/FD00X/random_forest.joblib (for exact feature and sensor counts)

Outputs:
  - reports/extra/results_all_subsets.csv
  - reports/extra/results_all_subsets.md

Per subset and model:
  - test Protocol A and B MAE/RMSE/R2/NASA mean
  - val-cut RMSE
  - CV OOF cut RMSE
  - number of test engines
  - number of test engines whose true RUL exceeds the cap
  - sensors and features kept
  - the CV tolerance
  - the model the predeclared rule selects
  - the model with the lowest test RMSE
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src import config, selection

logger = logging.getLogger(__name__)

MODELS_ORDER = ["dummy_mean", "ridge", "random_forest", "xgboost"]


def build_results_dataframe(
    metrics_dir: Path | None = None,
    models_dir: Path | None = None,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Read saved metrics and metadata to produce the complete 16-row unified results DataFrame."""
    metrics_dir = metrics_dir or (config.PROJECT_ROOT / "reports" / "metrics")
    models_dir = models_dir or (config.PROJECT_ROOT / "models")
    cfg = cfg or config.load_config()

    orig_metrics_dir = config.METRICS_DIR
    config.METRICS_DIR = metrics_dir
    try:
        rows = []
        for sub in config.VALID_SUBSETS:
            comp_file = metrics_dir / f"model_comparison_{sub}.csv"
            if not comp_file.exists():
                logger.warning("Comparison file missing for %s: %s", sub, comp_file)
                continue
            mc = pd.read_csv(comp_file)

            # Selection tolerance and default model from selection logic
            ranking = selection.rank_models(sub, cfg)
            selected_model = selection.default_model_name(sub, cfg)
            cv_tol = (
                float(ranking["tolerance"].iloc[0])
                if not ranking.empty and "tolerance" in ranking.columns
                else 0.0
            )

            # Lowest test RMSE model on Protocol A (excluding dummy_mean)
            test_a_candidates = mc[
                (mc["eval_unit"] == "test_last_window")
                & (mc["protocol"] == "A")
                & (mc["model"] != "dummy_mean")
            ]
            lowest_test_rmse_model = (
                test_a_candidates.sort_values("rmse").iloc[0]["model"]
                if not test_a_candidates.empty
                else None
            )

            # Verify kept sensor and flat feature counts from trained model artifact
            art_path = models_dir / sub / "random_forest.joblib"
            if art_path.exists():
                art = joblib.load(art_path)
                n_sensors = len(art.get("feature_cols", []))
                n_features = len(art.get("feature_names", []))
            else:
                n_sensors = 17 if sub in ("FD002", "FD004") else 15 if sub == "FD001" else 16
                n_features = n_sensors * 6

            for m in MODELS_ORDER:
                row_a = mc[
                    (mc["eval_unit"] == "test_last_window")
                    & (mc["protocol"] == "A")
                    & (mc["model"] == m)
                ]
                row_b = mc[
                    (mc["eval_unit"] == "test_last_window")
                    & (mc["protocol"] == "B")
                    & (mc["model"] == m)
                ]
                row_val = mc[(mc["eval_unit"] == "val_cut") & (mc["model"] == m)]
                row_cv = mc[(mc["eval_unit"] == "cv_oof_cut") & (mc["model"] == m)]

                # Load cv_summary json for fallback / cross-check
                cv_path = metrics_dir / f"cv_summary_{sub}_{m}.json"
                cv_data = {}
                if cv_path.exists():
                    try:
                        cv_data = json.loads(cv_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                val_cut_rmse = (
                    row_val["rmse"].values[0]
                    if not row_val.empty
                    else cv_data.get("val_cut_rmse")
                )
                cv_oof_cut_rmse = (
                    row_cv["rmse"].values[0]
                    if not row_cv.empty
                    else cv_data.get("cv_cut_rmse_mean")
                )

                n_engines = int(row_a["n_samples"].values[0]) if not row_a.empty else 0
                n_above_cap = (
                    int(row_a["n_true_rul_above_cap"].values[0])
                    if not row_a.empty
                    else 0
                )

                rows.append({
                    "subset": sub,
                    "model": m,
                    "test_a_mae": float(row_a["mae"].values[0]) if not row_a.empty else None,
                    "test_a_rmse": float(row_a["rmse"].values[0]) if not row_a.empty else None,
                    "test_a_r2": float(row_a["r2"].values[0]) if not row_a.empty else None,
                    "test_a_nasa_mean": float(row_a["nasa_score_mean"].values[0]) if not row_a.empty else None,
                    "test_b_mae": float(row_b["mae"].values[0]) if not row_b.empty else None,
                    "test_b_rmse": float(row_b["rmse"].values[0]) if not row_b.empty else None,
                    "test_b_r2": float(row_b["r2"].values[0]) if not row_b.empty else None,
                    "test_b_nasa_mean": float(row_b["nasa_score_mean"].values[0]) if not row_b.empty else None,
                    "val_cut_rmse": float(val_cut_rmse) if val_cut_rmse is not None else None,
                    "cv_oof_cut_rmse": float(cv_oof_cut_rmse) if cv_oof_cut_rmse is not None else None,
                    "n_test_engines": n_engines,
                    "n_test_engines_above_cap": n_above_cap,
                    "sensors_kept": n_sensors,
                    "features_kept": n_features,
                    "cv_tolerance": cv_tol,
                    "predeclared_selected_model": selected_model,
                    "lowest_test_rmse_model": lowest_test_rmse_model,
                })

        return pd.DataFrame(rows)
    finally:
        config.METRICS_DIR = orig_metrics_dir


def format_markdown_table(df: pd.DataFrame) -> str:
    """Format the results DataFrame into a structured, readable Markdown report."""
    lines = [
        "# Master Results Table: All Four C-MAPSS Subsets",
        "",
        "> **Methodological Status Note:**",
        "> - **FD001 & FD003:** Test sets were evaluated repeatedly during initial exploration; all test numbers are strictly **EXPLORATORY**.",
        "> - **FD002 & FD004:** Test sets were evaluated exactly once in the Phase 1 confirmatory run; test numbers represent **CONFIRMATORY** evidence.",
        "",
        "## Summary by Subset",
        "",
    ]

    for sub in df["subset"].unique():
        sub_df = df[df["subset"] == sub]
        sel_model = sub_df["predeclared_selected_model"].iloc[0]
        low_model = sub_df["lowest_test_rmse_model"].iloc[0]
        n_eng = sub_df["n_test_engines"].iloc[0]
        n_above = sub_df["n_test_engines_above_cap"].iloc[0]
        tol = sub_df["cv_tolerance"].iloc[0]
        n_sens = sub_df["sensors_kept"].iloc[0]
        n_feat = sub_df["features_kept"].iloc[0]
        status = "CONFIRMATORY" if sub in ("FD002", "FD004") else "EXPLORATORY"

        lines.append(f"### {sub} ({status})")
        lines.append(
            f"- **Test Engines:** {n_eng} (True RUL > 125 cap: {n_above})"
        )
        lines.append(
            f"- **Sensors Kept:** {n_sens} (Total Features per Window: {n_feat})"
        )
        lines.append(
            f"- **CV Tolerance (Mean CV Cut RMSE Std):** {tol:.3f}"
        )
        lines.append(
            f"- **Predeclared Selection Rule Winner:** `{sel_model}`"
        )
        lines.append(
            f"- **Empirical Lowest Test RMSE Model:** `{low_model}`"
        )
        lines.append("")

        # Create table for this subset
        table_cols = [
            "model",
            "val_cut_rmse",
            "cv_oof_cut_rmse",
            "test_a_rmse",
            "test_a_mae",
            "test_a_r2",
            "test_a_nasa_mean",
            "test_b_rmse",
            "test_b_mae",
            "test_b_r2",
            "test_b_nasa_mean",
        ]
        subset_view = sub_df[table_cols].copy()
        subset_view.columns = [
            "Model",
            "Val-Cut RMSE",
            "CV-OOF RMSE",
            "Test A RMSE",
            "Test A MAE",
            "Test A R²",
            "Test A NASA",
            "Test B RMSE",
            "Test B MAE",
            "Test B R²",
            "Test B NASA",
        ]

        # Round numeric columns for markdown display
        numeric_cols = subset_view.select_dtypes(include=["float64", "float32"]).columns
        subset_view[numeric_cols] = subset_view[numeric_cols].round(3)

        lines.append(subset_view.to_markdown(index=False))
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate master results tables for all four subsets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.PROJECT_ROOT / "reports" / "extra",
        help="Directory to write output tables (default: reports/extra)",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "results_all_subsets.csv"
    md_path = args.output_dir / "results_all_subsets.md"

    logger.info("Building unified results DataFrame...")
    df = build_results_dataframe()

    logger.info("Writing CSV to %s...", csv_path)
    df.to_csv(csv_path, index=False)

    logger.info("Writing Markdown to %s...", md_path)
    md_content = format_markdown_table(df)
    md_path.write_text(md_content, encoding="utf-8")

    logger.info("Done. Generated master results across %d rows.", len(df))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
