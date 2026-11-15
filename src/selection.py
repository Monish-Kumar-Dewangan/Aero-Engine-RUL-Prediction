"""The ONE implementation of model ranking and default-model choice (rule R10).

PREDECLARED RULE, fixed before any result existed:
    (1) best = the lowest validation-cut RMSE (val_cut_rmse);
    (2) tolerance = the MEAN of cv_cut_rmse_std over the models that have one (0.0 if none);
    (3) candidates = every model with val_cut_rmse <= best + tolerance;
    (4) default = the candidate that comes FIRST in config selection.complexity_order (simplest wins).
The tolerance is a deliberately conservative heuristic (fold std exceeds the standard error of the mean),
chosen because the validation pool is small. It does not depend on which model is best.
The default reflects this rule, NOT proof that the model is better. The validation numbers are optimistic:
the same validation cuts drove early stopping and this choice, and with a small pool they are noisy.
This module reads only the saved cross-validation summaries; it never reads official evaluation results.
Reference models (such as dummy_mean) are never ranked and never chosen.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

TABLE_COLUMNS = ["model", "val_cut_rmse", "val_window_rmse", "cv_cut_rmse_mean", "cv_cut_rmse_std"]
RANK_COLUMNS = TABLE_COLUMNS + ["tolerance", "within_tolerance_of_best", "is_default"]


# ---------------------------------------------------------------- reading the saved summaries
def _to_float(value) -> float:
    """Missing or null JSON values become NaN."""
    return float("nan") if value is None else float(value)


def load_selection_table(subset: str, cfg: dict) -> pd.DataFrame:
    """One row per ranked model that has a saved summary: reports/metrics/cv_summary_{subset}_{model}.json.

    Models are the enabled ones from the config (models plus the deep model if enabled), never reference
    models. CV columns are NaN for models without cross-validation (deep models).
    """
    rows = []
    for model in config.enabled_models(cfg):
        if model in cfg["reference_models"]:
            continue
        path = config.METRICS_DIR / f"cv_summary_{subset}_{model}.json"
        if not path.exists():
            logger.warning("No summary for %s on %s (%s); it is left out of the ranking.", model, subset, path.name)
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path.name} is not valid JSON: {error}") from error
        row = {"model": model, **{col: _to_float(data.get(col)) for col in TABLE_COLUMNS[1:]}}
        if np.isnan(row["val_cut_rmse"]):
            logger.warning("%s has no val_cut_rmse; it is left out of the ranking.", path.name)
            continue
        rows.append(row)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


# ---------------------------------------------------------------- the rule
def _rankable(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows that may be ranked: no reference models, a real val_cut_rmse, every model in complexity_order."""
    rows = table[~table["model"].isin(cfg["reference_models"])].dropna(subset=["val_cut_rmse"])
    order = cfg["selection"]["complexity_order"]
    unknown = [m for m in rows["model"] if m not in order]
    if unknown:
        raise ValueError(f"model(s) not listed in selection.complexity_order: {', '.join(unknown)}")
    # Sort by RMSE, then by simplicity, so every later step is deterministic even with exact ties.
    rank_key = rows["model"].map(order.index)
    return rows.assign(_order=rank_key).sort_values(["val_cut_rmse", "_order"]).drop(columns="_order").reset_index(drop=True)


def _tolerance(ranked: pd.DataFrame) -> float:
    """Mean cv_cut_rmse_std over the models that have one; 0.0 when none do."""
    spreads = ranked["cv_cut_rmse_std"].dropna()
    return float(spreads.mean()) if len(spreads) else 0.0


def choose_default_model(table: pd.DataFrame, cfg: dict) -> tuple[str, str]:
    """Apply the predeclared rule. Returns (model_name, one-sentence reason with the numbers)."""
    ranked = _rankable(table, cfg)
    if ranked.empty:
        raise ValueError("No rankable models in the table: run `python -m src.train` first.")
    order = cfg["selection"]["complexity_order"]
    tolerance = _tolerance(ranked)
    best_name, best_rmse = ranked.loc[0, "model"], float(ranked.loc[0, "val_cut_rmse"])
    candidates = ranked[ranked["val_cut_rmse"] <= best_rmse + tolerance]
    default = min(candidates["model"], key=order.index)
    rmse_of = dict(zip(ranked["model"], ranked["val_cut_rmse"]))

    if default == best_name and len(candidates) == 1:
        reason = (f"{default} is the outright lowest validation-cut RMSE model ({best_rmse:.2f}); "
                  f"no other model is within the tolerance of {tolerance:.2f}.")
    elif default == best_name:
        reason = (f"{default} has the lowest validation-cut RMSE ({best_rmse:.2f}) and is also the simplest of the "
                  f"{len(candidates)} models within the tolerance of {tolerance:.2f}, so the evidence does not separate them.")
    else:
        reason = (f"{default} (validation-cut RMSE {rmse_of[default]:.2f}) is chosen over {best_name} (lowest, "
                  f"{best_rmse:.2f}) because it is simpler and within the tolerance of {tolerance:.2f}; the evidence "
                  f"does not separate the {len(candidates)} models within tolerance.")
    return default, reason


def rank_table(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rank a selection table: sorted by val_cut_rmse, plus tolerance, within_tolerance_of_best, is_default.

    When more than one model is within tolerance no winner is declared: is_default only marks the
    choice made by the predeclared simplicity rule.
    """
    ranked = _rankable(table, cfg)
    if ranked.empty:
        return pd.DataFrame(columns=RANK_COLUMNS)
    default, _ = choose_default_model(ranked, cfg)
    tolerance = _tolerance(ranked)
    best_rmse = float(ranked["val_cut_rmse"].min())
    ranked["tolerance"] = tolerance
    ranked["within_tolerance_of_best"] = ranked["val_cut_rmse"] <= best_rmse + tolerance
    ranked["is_default"] = ranked["model"] == default
    return ranked[RANK_COLUMNS]


# ---------------------------------------------------------------- public entry points
def rank_models(subset: str, cfg: dict) -> pd.DataFrame:
    """The ranking for a subset, built from the saved cross-validation summaries."""
    return rank_table(load_selection_table(subset, cfg), cfg)


def default_model_name(subset: str, cfg: dict) -> str | None:
    """The default model chosen by the predeclared rule, or None when no model has been trained."""
    table = _rankable(load_selection_table(subset, cfg), cfg)
    return None if table.empty else choose_default_model(table, cfg)[0]


def _no_results_message(subset: str) -> str:
    """What to say when no model has validation results yet."""
    return f"No trained models with validation results were found for {subset}. Run `python -m src.train` first."


def default_model_reason(subset: str, cfg: dict) -> str:
    """One plain sentence explaining the default choice (or why there is none)."""
    table = _rankable(load_selection_table(subset, cfg), cfg)
    if table.empty:
        return _no_results_message(subset)
    return choose_default_model(table, cfg)[1]


def main() -> None:
    """Print the ranking and the default model for the configured subset (saved summaries only)."""
    cfg = config.load_config()
    subset = cfg["subset"]
    table = load_selection_table(subset, cfg)  # read the summaries once
    ranking = rank_table(table, cfg)
    if ranking.empty:  # nothing to rank: stop with a message and a non-zero exit code
        raise SystemExit(_no_results_message(subset))
    name, reason = choose_default_model(table, cfg)
    logger.info("Ranking for %s (validation-cut RMSE is optimistic: those cuts also drove early stopping):\n%s",
                subset, ranking.to_string(index=False))
    logger.info("Default model: %s. %s", name, reason)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
