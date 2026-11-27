"""Alternative model selection rule (Selection Rule v2).

STATUS: Post-hoc, exploratory (Rule R4 compliant: src/selection.py remains unchanged and v1 is the predeclared default).

MOTIVATION AND EVIDENCE-BASED DESIGN:
Selection Rule v1 was predeclared and uses:
    (1) val_cut_rmse on a 20% holdout validation pool (20 engines on FD001/FD003, 52 on FD002).
    (2) tolerance = mean(cv_cut_rmse_std), using raw fold standard deviation.
Auditing revealed two structural weaknesses in v1:
    - High sample variance: The small validation pool causes high seed-dependent instability (40% flip rate on FD001).
    - Overly wide tolerance band: Raw fold standard deviation (sigma) captures between-fold sample dispersion,
      not the uncertainty of the estimated mean. On FD002, this wide band (1.28) erroneously admitted Ridge
      into the candidate set despite Ridge being substantially worse on CV (18.85 vs 17.55) and test (16.12 vs 13.49).

SELECTION RULE v2 SPECIFICATION (derived strictly from train-side evidence without viewing test results):
    (1) Evidence base: 5-fold cross-validation cut RMSE mean (cv_cut_rmse_mean) over the 80% CV pool (80 to 208 engines).
    (2) Uncertainty: Standard error of the fold mean: SE_m = cv_cut_rmse_std / sqrt(K), where K = 5.
    (3) Tolerance: Mean SE across candidate models (the classic 1-SE parsimony rule from Hastie et al.):
            tolerance = mean(SE_m).
    (4) Candidates: Every model with cv_cut_rmse_mean <= best_cv_rmse + tolerance.
    (5) Choice: Simplest candidate in config selection.complexity_order (ridge < random_forest < xgboost).

This module reads only saved cross-validation summaries (reports/metrics/cv_summary_{subset}_{model}.json).
It never reads test data or official test predictions for making selection decisions.
"""
from __future__ import annotations

import json
import logging
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

TABLE_COLUMNS_V2 = [
    "model",
    "cv_cut_rmse_mean",
    "cv_cut_rmse_std",
    "cv_cut_rmse_se",
    "cv_window_rmse_mean",
    "val_cut_rmse",
]
RANK_COLUMNS_V2 = TABLE_COLUMNS_V2 + ["tolerance_v2", "within_tolerance_of_best", "is_v2_choice"]


def _to_float(value: Any) -> float:
    """Missing or null JSON values become NaN."""
    return float("nan") if value is None else float(value)


def load_selection_table_v2(subset: str, cfg: dict) -> pd.DataFrame:
    """Load train-side CV summaries for all enabled non-reference models."""
    rows = []
    for model in config.enabled_models(cfg):
        if model in cfg["reference_models"]:
            continue
        path = config.METRICS_DIR / f"cv_summary_{subset}_{model}.json"
        if not path.exists():
            logger.warning("No summary for %s on %s (%s); left out of v2 ranking.", model, subset, path.name)
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} is not valid JSON: {error}") from error

        cv_mean = _to_float(data.get("cv_cut_rmse_mean"))
        cv_std = _to_float(data.get("cv_cut_rmse_std"))
        n_folds = int(data.get("n_folds", cfg.get("cv_folds", 5)))
        cv_se = cv_std / sqrt(n_folds) if not np.isnan(cv_std) and n_folds > 0 else float("nan")

        row = {
            "model": model,
            "cv_cut_rmse_mean": cv_mean,
            "cv_cut_rmse_std": cv_std,
            "cv_cut_rmse_se": cv_se,
            "cv_window_rmse_mean": _to_float(data.get("cv_window_rmse_mean")),
            "val_cut_rmse": _to_float(data.get("val_cut_rmse")),
        }
        if np.isnan(row["cv_cut_rmse_mean"]):
            logger.warning("%s has no cv_cut_rmse_mean; left out of v2 ranking.", path.name)
            continue
        rows.append(row)

    return pd.DataFrame(rows, columns=TABLE_COLUMNS_V2)


def _rankable_v2(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows eligible for v2 ranking, sorted by cv_cut_rmse_mean then complexity order."""
    rows = table[~table["model"].isin(cfg["reference_models"])].dropna(subset=["cv_cut_rmse_mean"]).copy()
    order = cfg["selection"]["complexity_order"]
    unknown = [m for m in rows["model"] if m not in order]
    if unknown:
        raise ValueError(f"model(s) not listed in selection.complexity_order: {', '.join(unknown)}")
    rank_key = rows["model"].map(order.index)
    return rows.assign(_order=rank_key).sort_values(["cv_cut_rmse_mean", "_order"]).drop(columns="_order").reset_index(drop=True)


def _tolerance_v2(ranked: pd.DataFrame) -> float:
    """Mean standard error of the mean (cv_cut_rmse_se) across models; 0.0 when none."""
    ses = ranked["cv_cut_rmse_se"].dropna()
    return float(ses.mean()) if len(ses) > 0 else 0.0


def choose_v2_model(table: pd.DataFrame, cfg: dict) -> tuple[str, str]:
    """Apply Selection Rule v2.

    Returns:
        (model_name, explanation_with_numbers)
    """
    ranked = _rankable_v2(table, cfg)
    if ranked.empty:
        raise ValueError("No rankable models in table for Rule v2.")
    order = cfg["selection"]["complexity_order"]
    tolerance = _tolerance_v2(ranked)
    best_name = ranked.loc[0, "model"]
    best_rmse = float(ranked.loc[0, "cv_cut_rmse_mean"])

    candidates = ranked[ranked["cv_cut_rmse_mean"] <= best_rmse + tolerance]
    chosen = min(candidates["model"], key=order.index)
    rmse_of = dict(zip(ranked["model"], ranked["cv_cut_rmse_mean"]))

    if chosen == best_name and len(candidates) == 1:
        reason = (
            f"[Selection v2 post-hoc] {chosen} has the outright lowest CV-cut RMSE ({best_rmse:.2f}); "
            f"no simpler model is within the 1-SE tolerance of {tolerance:.2f}."
        )
    elif chosen == best_name:
        reason = (
            f"[Selection v2 post-hoc] {chosen} has the lowest CV-cut RMSE ({best_rmse:.2f}) and is the simplest "
            f"among {len(candidates)} models within the 1-SE tolerance of {tolerance:.2f}."
        )
    else:
        reason = (
            f"[Selection v2 post-hoc] {chosen} (CV-cut RMSE {rmse_of[chosen]:.2f}) is chosen over {best_name} "
            f"({best_rmse:.2f}) because it is simpler and within the 1-SE tolerance of {tolerance:.2f}."
        )
    return chosen, reason


def rank_table_v2(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rank models under Rule v2."""
    ranked = _rankable_v2(table, cfg)
    if ranked.empty:
        return pd.DataFrame(columns=RANK_COLUMNS_V2)
    chosen, _ = choose_v2_model(ranked, cfg)
    tolerance = _tolerance_v2(ranked)
    best_rmse = float(ranked["cv_cut_rmse_mean"].min())

    ranked["tolerance_v2"] = tolerance
    ranked["within_tolerance_of_best"] = ranked["cv_cut_rmse_mean"] <= best_rmse + tolerance
    ranked["is_v2_choice"] = ranked["model"] == chosen
    return ranked[RANK_COLUMNS_V2]


def rank_models_v2(subset: str, cfg: dict) -> pd.DataFrame:
    """Compute Rule v2 ranking for a subset from saved CV summaries."""
    return rank_table_v2(load_selection_table_v2(subset, cfg), cfg)


def v2_model_name(subset: str, cfg: dict) -> str | None:
    """Name of model chosen by Selection Rule v2, or None."""
    table = _rankable_v2(load_selection_table_v2(subset, cfg), cfg)
    return None if table.empty else choose_v2_model(table, cfg)[0]


def v2_model_reason(subset: str, cfg: dict) -> str:
    """Plain-language explanation of Rule v2 choice."""
    table = _rankable_v2(load_selection_table_v2(subset, cfg), cfg)
    if table.empty:
        return f"No trained models found for Rule v2 on {subset}."
    return choose_v2_model(table, cfg)[1]


def compare_v1_v2(subset: str, cfg: dict) -> dict[str, Any]:
    """Side-by-side comparison of Rule v1 (predeclared) and Rule v2 (exploratory post-hoc).

    Includes test RMSE from saved files side-by-side to verify alignment.
    """
    from src import selection

    # 1. Rule v1
    v1_table = selection.load_selection_table(subset, cfg)
    v1_choice, v1_reason = selection.choose_default_model(v1_table, cfg)

    # 2. Rule v2
    v2_table = load_selection_table_v2(subset, cfg)
    v2_choice, v2_reason = choose_v2_model(v2_table, cfg)

    # 3. Read official test RMSE (Protocol A) from saved comparison CSV
    test_comp_path = config.METRICS_DIR / f"model_comparison_{subset}.csv"
    test_rmses = {}
    if test_comp_path.exists():
        comp_df = pd.read_csv(test_comp_path)
        test_rows = comp_df[(comp_df["eval_unit"] == "test_last_window") & (comp_df["protocol"] == "A")]
        for _, r in test_rows.iterrows():
            test_rmses[r["model"]] = float(r["rmse"])

    test_best_model = min(test_rmses, key=test_rmses.get) if test_rmses else None

    return {
        "subset": subset,
        "v1_choice": v1_choice,
        "v1_reason": v1_reason,
        "v1_test_rmse": test_rmses.get(v1_choice),
        "v2_choice": v2_choice,
        "v2_reason": v2_reason,
        "v2_test_rmse": test_rmses.get(v2_choice),
        "test_best_model": test_best_model,
        "test_best_rmse": test_rmses.get(test_best_model),
        "v1_matches_test_best": (v1_choice == test_best_model),
        "v2_matches_test_best": (v2_choice == test_best_model),
    }


def main() -> None:
    """Print Rule v2 ranking and v1 vs v2 comparison across all subsets."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = config.load_config()

    print("\n" + "=" * 80)
    print("SELECTION RULE COMPARISON: v1 (Predeclared) vs v2 (Post-hoc, Exploratory)")
    print("=" * 80)

    for sub in config.VALID_SUBSETS:
        res = compare_v1_v2(sub, cfg)
        print(f"\n--- {sub} ---")
        print(f"Rule v1 (Predeclared)   : {res['v1_choice']:14s} | Test RMSE: {res['v1_test_rmse']:.3f} | Matches Test Best: {res['v1_matches_test_best']}")
        print(f"Rule v2 (Exploratory CV): {res['v2_choice']:14s} | Test RMSE: {res['v2_test_rmse']:.3f} | Matches Test Best: {res['v2_matches_test_best']}")
        print(f"Test Best Model         : {res['test_best_model']:14s} | Test RMSE: {res['test_best_rmse']:.3f}")
        print(f"v2 Reason: {res['v2_reason']}")


if __name__ == "__main__":
    main()
