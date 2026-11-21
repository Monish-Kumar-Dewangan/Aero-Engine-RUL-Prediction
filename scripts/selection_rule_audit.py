"""Audit of the predeclared selection rule and validation pool uncertainty.

Protocol:
1. Selection Rule v1 Reproduction:
   For all four subsets (FD001, FD002, FD003, FD004):
     - Loads saved cross-validation summaries (reports/metrics/cv_summary_{subset}_{model}.json)
       and official model comparison metrics (reports/metrics/model_comparison_{subset}.csv).
     - Identifies the validation-cut best model and its RMSE.
     - Computes the predeclared tolerance: mean(cv_cut_rmse_std).
     - Determines the eligible candidate set (val_cut_rmse <= best + tolerance).
     - Determines the chosen model via parsimony order (ridge < random_forest < xgboost).
     - Quantifies the validation RMSE gap (chosen vs best) and official test RMSE gap (chosen vs test-best).
     - Assesses whether the test-best model was within the validation tolerance band.

2. Validation Pool Weakness Quantification:
   - Records validation pool size (number of validation engines and simulated cuts).
   - Performs engine-level paired cluster bootstrap (2,000 resamples with replacement, seed 42)
     on saved validation cuts (reports/metrics/val_cut_{subset}_{model}.csv) for all model pairs:
     computes point diff, bootstrap mean, and 95% confidence intervals [2.5%, 97.5%].
   - Tests whether validation-cut performance differences between candidate models are
     statistically distinguishable from zero given the small validation pool.

Outputs:
  - reports/extra/selection_rule_audit.csv
  - reports/extra/validation_pool_bootstrap.csv

Run from project root:
    python scripts/selection_rule_audit.py
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config, selection

logger = logging.getLogger(__name__)


def audit_subset_selection(subset: str, cfg: dict) -> dict[str, Any]:
    """Reproduce Selection Rule v1 and compare against official test results for one subset."""
    table = selection.load_selection_table(subset, cfg)
    ranked = selection.rank_table(table, cfg)

    # 1. Validation metrics
    best_val_row = ranked.iloc[0]
    best_val_model = str(best_val_row["model"])
    best_val_rmse = float(best_val_row["val_cut_rmse"])
    tolerance = float(best_val_row["tolerance"])

    eligible_df = ranked[ranked["within_tolerance_of_best"]]
    eligible_set = eligible_df["model"].tolist()

    chosen_model, choice_reason = selection.choose_default_model(table, cfg)
    chosen_val_rmse = float(ranked.loc[ranked["model"] == chosen_model, "val_cut_rmse"].iloc[0])
    val_rmse_gap = chosen_val_rmse - best_val_rmse

    # 2. Validation pool size
    val_cut_path = config.METRICS_DIR / f"val_cut_{subset}_{chosen_model}.csv"
    if val_cut_path.exists():
        val_df = pd.read_csv(val_cut_path)
        n_val_engines = int(val_df["unit_id"].nunique())
        n_val_cuts = len(val_df)
    else:
        # Fall back to CV summary
        summ_path = config.METRICS_DIR / f"cv_summary_{subset}_{chosen_model}.json"
        summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
        n_val_engines = int(summ.get("n_val_pool_engines", 0))
        n_val_cuts = int(summ.get("val_cut_metrics", {}).get("n_samples", 0))

    # 3. Official test metrics (Protocol A)
    comp_path = config.METRICS_DIR / f"model_comparison_{subset}.csv"
    test_rmses: dict[str, float] = {}
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        test_rows = comp_df[(comp_df["eval_unit"] == "test_last_window") & (comp_df["protocol"] == "A")]
        for _, r in test_rows.iterrows():
            test_rmses[str(r["model"])] = float(r["rmse"])

    if test_rmses:
        test_best_model = min(test_rmses, key=test_rmses.get)
        test_best_rmse = test_rmses[test_best_model]
        chosen_test_rmse = test_rmses.get(chosen_model, float("nan"))
        test_rmse_gap = chosen_test_rmse - test_best_rmse
    else:
        test_best_model = "unknown"
        test_best_rmse = float("nan")
        chosen_test_rmse = float("nan")
        test_rmse_gap = float("nan")

    # Is test-best model inside validation tolerance band?
    test_best_val_row = ranked[ranked["model"] == test_best_model]
    if not test_best_val_row.empty:
        test_best_val_rmse = float(test_best_val_row["val_cut_rmse"].iloc[0])
        test_best_in_tolerance = bool(test_best_val_rmse <= best_val_rmse + tolerance)
    else:
        test_best_in_tolerance = False

    return {
        "subset": subset,
        "n_val_engines": n_val_engines,
        "n_val_cuts": n_val_cuts,
        "best_val_model": best_val_model,
        "best_val_rmse": best_val_rmse,
        "tolerance": tolerance,
        "eligible_set": ", ".join(eligible_set),
        "chosen_model": chosen_model,
        "chosen_val_rmse": chosen_val_rmse,
        "val_rmse_gap": val_rmse_gap,
        "test_best_model": test_best_model,
        "test_best_rmse": test_best_rmse,
        "chosen_test_rmse": chosen_test_rmse,
        "test_rmse_gap": test_rmse_gap,
        "test_best_in_tolerance": test_best_in_tolerance,
        "choice_reason": choice_reason,
    }


def run_val_pool_bootstrap(
    subset: str,
    models: list[str] = ("ridge", "random_forest", "xgboost"),
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Perform engine-level cluster bootstrap on validation cuts for all model pairs."""
    dfs = {}
    for m in models:
        path = config.METRICS_DIR / f"val_cut_{subset}_{m}.csv"
        if not path.exists():
            logger.warning("Missing %s for val bootstrap.", path.name)
            continue
        df = pd.read_csv(path)
        dfs[m] = df[["unit_id", "cycle", "y_true", "y_pred"]].rename(columns={"y_pred": f"y_pred_{m}"})

    if len(dfs) < 2:
        return pd.DataFrame()

    # Merge on unit_id and cycle
    base_m = list(dfs.keys())[0]
    merged = dfs[base_m].copy()
    for m in list(dfs.keys())[1:]:
        merged = pd.merge(merged, dfs[m][["unit_id", "cycle", f"y_pred_{m}"]], on=["unit_id", "cycle"], how="inner")

    unique_units = merged["unit_id"].unique()
    n_units = len(unique_units)
    unit_indices = {u: np.where(merged["unit_id"] == u)[0] for u in unique_units}

    rng = np.random.default_rng(seed)
    # Pre-draw engine resamples: shape (n_resamples, n_units)
    resample_units = rng.choice(unique_units, size=(n_resamples, n_units), replace=True)

    y_true = merged["y_true"].to_numpy()
    results = []

    pairs = [
        ("random_forest", "xgboost"),
        ("ridge", "xgboost"),
        ("ridge", "random_forest"),
    ]

    for m1, m2 in pairs:
        if m1 not in dfs or m2 not in dfs:
            continue
        p1 = merged[f"y_pred_{m1}"].to_numpy()
        p2 = merged[f"y_pred_{m2}"].to_numpy()

        point_rmse1 = float(np.sqrt(np.mean((y_true - p1) ** 2)))
        point_rmse2 = float(np.sqrt(np.mean((y_true - p2) ** 2)))
        point_diff = point_rmse1 - point_rmse2

        diffs = np.empty(n_resamples, dtype=np.float64)
        for b in range(n_resamples):
            b_units = resample_units[b]
            row_idx = np.concatenate([unit_indices[u] for u in b_units])
            yt_b = y_true[row_idx]
            r1_b = np.sqrt(np.mean((yt_b - p1[row_idx]) ** 2))
            r2_b = np.sqrt(np.mean((yt_b - p2[row_idx]) ** 2))
            diffs[b] = r1_b - r2_b

        ci_lower, ci_upper = np.percentile(diffs, [2.5, 97.5])
        spans_zero = bool(ci_lower <= 0 <= ci_upper)

        results.append({
            "subset": subset,
            "comparison": f"{m1}_vs_{m2}",
            "model_1": m1,
            "model_2": m2,
            "point_rmse_1": point_rmse1,
            "point_rmse_2": point_rmse2,
            "point_diff": point_diff,
            "bootstrap_mean_diff": float(np.mean(diffs)),
            "bootstrap_std": float(np.std(diffs, ddof=1)),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "spans_zero": spans_zero,
            "n_val_engines": n_units,
            "n_val_cuts": len(merged),
        })

    return pd.DataFrame(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Selection Rule v1 and quantify validation pool uncertainty.")
    parser.add_argument("--resamples", type=int, default=2000, help="Number of bootstrap resamples (default 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap (default 42)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = config.load_config()

    extra_dir = config.PROJECT_ROOT / "reports" / "extra"
    extra_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    boot_rows = []

    logger.info("Starting Selection Rule Audit across all subsets...")
    for sub in config.VALID_SUBSETS:
        logger.info("Auditing selection rule for %s...", sub)
        audit_res = audit_subset_selection(sub, cfg)
        audit_rows.append(audit_res)

        logger.info("Running engine-level validation-cut bootstrap for %s (%d resamples)...", sub, args.resamples)
        boot_df = run_val_pool_bootstrap(sub, n_resamples=args.resamples, seed=args.seed)
        if not boot_df.empty:
            boot_rows.append(boot_df)

    audit_df = pd.DataFrame(audit_rows)
    audit_out_path = extra_dir / "selection_rule_audit.csv"
    audit_df.to_csv(audit_out_path, index=False)
    logger.info("Saved selection rule audit table to %s", audit_out_path)

    if boot_rows:
        all_boot_df = pd.concat(boot_rows, ignore_index=True)
        boot_out_path = extra_dir / "validation_pool_bootstrap.csv"
        all_boot_df.to_csv(boot_out_path, index=False)
        logger.info("Saved validation-cut bootstrap table to %s", boot_out_path)

    # Print summary
    print("\n" + "=" * 90)
    print("SELECTION RULE v1 AUDIT SUMMARY")
    print("=" * 90)
    summary_cols = [
        "subset", "n_val_engines", "best_val_model", "tolerance",
        "eligible_set", "chosen_model", "val_rmse_gap", "test_best_model", "test_rmse_gap"
    ]
    print(audit_df[summary_cols].to_string(index=False))

    if boot_rows:
        print("\n" + "=" * 90)
        print("VALIDATION POOL BOOTSTRAP 95% CIs (Model_1 - Model_2 RMSE diff on val cuts)")
        print("=" * 90)
        boot_summary_cols = ["subset", "comparison", "point_diff", "ci_lower", "ci_upper", "spans_zero"]
        print(all_boot_df[boot_summary_cols].to_string(index=False))

    return 0


if __name__ == "__main__":
    main()
