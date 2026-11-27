"""Unit tests for src/selection_v2.py (Selection Rule v2)."""
from __future__ import annotations

import math
import pandas as pd
import pytest

from src import config, selection_v2


@pytest.fixture()
def sample_v2_table():
    """Synthetic CV table for testing Selection Rule v2."""
    return pd.DataFrame([
        {
            "model": "ridge",
            "cv_cut_rmse_mean": 18.0,
            "cv_cut_rmse_std": 1.5,
            "cv_cut_rmse_se": 1.5 / math.sqrt(5),
            "cv_window_rmse_mean": 16.0,
            "val_cut_rmse": 17.5,
        },
        {
            "model": "random_forest",
            "cv_cut_rmse_mean": 16.5,
            "cv_cut_rmse_std": 1.2,
            "cv_cut_rmse_se": 1.2 / math.sqrt(5),
            "cv_window_rmse_mean": 15.0,
            "val_cut_rmse": 16.0,
        },
        {
            "model": "xgboost",
            "cv_cut_rmse_mean": 15.0,
            "cv_cut_rmse_std": 1.0,
            "cv_cut_rmse_se": 1.0 / math.sqrt(5),
            "cv_window_rmse_mean": 14.0,
            "val_cut_rmse": 14.5,
        },
    ])


def test_choose_v2_model_clear_winner(sample_v2_table, small_cfg):
    """When best model is lower by more than tolerance, it is chosen outright."""
    # Best is xgboost (15.0). Tolerance = mean(se) = mean(0.67, 0.54, 0.45) = ~0.55.
    # RF is 16.5 > 15.0 + 0.55 = 15.55 -> only xgboost eligible.
    chosen, reason = selection_v2.choose_v2_model(sample_v2_table, small_cfg)
    assert chosen == "xgboost"
    assert "lowest CV-cut RMSE" in reason


def test_choose_v2_model_simpler_within_tolerance(sample_v2_table, small_cfg):
    """When a simpler model is within the 1-SE tolerance of best, simpler wins."""
    # Modify RF to be within tolerance (e.g. 15.2 vs best 15.0 with tolerance ~0.55)
    tbl = sample_v2_table.copy()
    tbl.loc[tbl["model"] == "random_forest", "cv_cut_rmse_mean"] = 15.2
    chosen, reason = selection_v2.choose_v2_model(tbl, small_cfg)
    assert chosen == "random_forest"
    assert "simpler and within the 1-SE tolerance" in reason


def test_rank_table_v2_structure(sample_v2_table, small_cfg):
    """Ensure rank_table_v2 produces expected columns and flags."""
    ranked = selection_v2.rank_table_v2(sample_v2_table, small_cfg)
    assert "is_v2_choice" in ranked.columns
    assert "tolerance_v2" in ranked.columns
    assert "within_tolerance_of_best" in ranked.columns
    assert ranked["is_v2_choice"].sum() == 1
    assert ranked.iloc[0]["model"] == "xgboost"


def test_v2_on_production_data(small_cfg, monkeypatch: pytest.MonkeyPatch):
    """Verify that on all existing saved summaries, Rule v2 selects xgboost."""
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    for sub in config.VALID_SUBSETS:
        res = selection_v2.compare_v1_v2(sub, small_cfg)
        assert res["v2_choice"] == "xgboost", f"Expected v2 to select xgboost on {sub}, got {res['v2_choice']}"
        assert res["v2_matches_test_best"] is True
