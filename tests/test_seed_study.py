"""Tests for scripts/seed_study.py: multi-seed iteration, paired bootstrap, and anti-leakage guarantees."""
from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from scripts import seed_study
from src import config, data_loader, preprocessing


@pytest.fixture()
def synthetic_data(make_raw_files, small_cfg):
    """Synthetic FD001 dataset with raw files."""
    return make_raw_files("FD001", n_train=20, n_test=6, seed=0)


def test_run_seed_iteration_synthetic(synthetic_data, small_cfg):
    """Verify that run_seed_iteration executes cleanly on small synthetic data."""
    results = seed_study.run_seed_iteration("FD001", seed=42, cfg=small_cfg, models_to_run=["ridge"])
    assert len(results) == 2  # 1 val_cut + 1 test_last_window
    val_res = [r for r in results if r["eval_unit"] == "val_cut"][0]
    test_res = [r for r in results if r["eval_unit"] == "test_last_window"][0]

    assert val_res["model"] == "ridge"
    assert val_res["rmse"] > 0
    assert test_res["protocol"] == "A"
    assert test_res["rmse"] > 0


def test_seed_study_no_leakage_guarantees(synthetic_data, small_cfg, monkeypatch):
    """Ensure preprocessor is fit only on training engines, and official test data is never fit upon."""
    fit_dfs_seen: list[pd.DataFrame] = []
    original_fit = preprocessing.Preprocessor.fit

    def spy_fit(self, df):
        fit_dfs_seen.append(df)
        return original_fit(self, df)

    monkeypatch.setattr(preprocessing.Preprocessor, "fit", spy_fit)

    # Track when load_test is called
    test_loaded_df = None
    original_load_test = data_loader.load_test

    def spy_load_test(subset):
        nonlocal test_loaded_df
        test_loaded_df = original_load_test(subset)
        return test_loaded_df

    monkeypatch.setattr(data_loader, "load_test", spy_load_test)

    # Run one seed iteration
    _ = seed_study.run_seed_iteration("FD001", seed=999, cfg=small_cfg, models_to_run=["ridge"])

    assert len(fit_dfs_seen) == 2  # 1 for cv_pool, 1 for full train pool
    assert test_loaded_df is not None
    train_raw = data_loader.load_train("FD001")
    train_ids = set(train_raw["unit_id"].unique())
    for seen_df in fit_dfs_seen:
        # Ensure test dataframe object is never fitted upon
        assert seen_df is not test_loaded_df
        # Ensure engines fitted upon belong strictly to training set
        assert set(seen_df["unit_id"].unique()).issubset(train_ids)


def test_paired_bootstrap_calculation(tmp_path, monkeypatch):
    """Verify bootstrap math, percentile intervals, and structure."""
    monkeypatch.setattr(config, "METRICS_DIR", tmp_path)

    # Create synthetic test prediction tables for 20 engines
    rng = np.random.default_rng(123)
    n_engines = 20
    true_capped = rng.uniform(10, 125, size=n_engines)
    pred_rf = true_capped + rng.normal(0, 10, size=n_engines)
    pred_xgb = true_capped + rng.normal(0, 8, size=n_engines)

    df_rf = pd.DataFrame({
        "unit_id": np.arange(1, n_engines + 1),
        "rul_true_capped": true_capped,
        "rul_pred": pred_rf,
    })
    df_xgb = pd.DataFrame({
        "unit_id": np.arange(1, n_engines + 1),
        "rul_true_capped": true_capped,
        "rul_pred": pred_xgb,
    })

    df_rf.to_csv(tmp_path / "test_predictions_FD001_random_forest.csv", index=False)
    df_xgb.to_csv(tmp_path / "test_predictions_FD001_xgboost.csv", index=False)

    boot_df = seed_study.run_paired_bootstrap("FD001", n_resamples=500, seed=42)
    assert len(boot_df) == 1
    row = boot_df.iloc[0]
    assert row["ci_lower"] <= row["bootstrap_mean_diff"] <= row["ci_upper"]
    assert row["n_resamples"] == 500
    assert "p_value_a_le_b" in row


def test_evaluate_selection_rule_across_seeds(small_cfg):
    """Verify rule evaluation across synthetic multi-seed results."""
    records = []
    # 5 seeds with val_cut RMSEs
    # Seeds 1, 2, 3: RF within tolerance of XGB -> picks RF
    # Seed 4: Ridge within tolerance of XGB -> picks Ridge
    # Seed 5: Only XGB within tolerance -> picks XGB
    data = [
        (1, 16.0, 14.0, 13.5),
        (2, 16.0, 14.1, 13.6),
        (3, 16.0, 14.2, 13.4),
        (4, 14.5, 15.5, 14.0),
        (5, 17.0, 16.0, 13.0),
    ]
    for seed, r_rmse, rf_rmse, x_rmse in data:
        for m, val in [("ridge", r_rmse), ("random_forest", rf_rmse), ("xgboost", x_rmse)]:
            records.append({
                "seed": seed,
                "subset": "FD001",
                "model": m,
                "eval_unit": "val_cut",
                "protocol": "n/a",
                "n_samples": 600,
                "rmse": val,
                "mae": val - 2.0,
                "r2": 0.85,
                "nasa_score_mean": 4.0,
            })
    seed_df = pd.DataFrame(records)
    eval_res = seed_study.evaluate_selection_rule_across_seeds(seed_df, "FD001", small_cfg)
    assert eval_res["n_seeds"] == 5
    assert eval_res["modal_choice"] == "random_forest"
    assert eval_res["flips"] == 2
    assert eval_res["flip_rate"] == 0.4


def test_run_all_paired_bootstraps(tmp_path, monkeypatch):
    """Verify run_all_paired_bootstraps produces expected pairs and metrics across subsets."""
    monkeypatch.setattr(config, "METRICS_DIR", tmp_path)

    rng = np.random.default_rng(42)
    n_engines = 15
    for sub in ["FD001"]:
        true_capped = rng.uniform(10, 125, size=n_engines)
        for m in ["ridge", "random_forest", "xgboost"]:
            df = pd.DataFrame({
                "unit_id": np.arange(1, n_engines + 1),
                "rul_true_capped": true_capped,
                "rul_pred": true_capped + rng.normal(0, 10, size=n_engines),
            })
            df.to_csv(tmp_path / f"test_predictions_{sub}_{m}.csv", index=False)

    out_file = tmp_path / "paired_bootstrap_all.csv"
    res_df = seed_study.run_all_paired_bootstraps(
        subsets=["FD001"],
        model_pairs=[("random_forest", "xgboost"), ("ridge", "xgboost")],
        n_resamples=100,
        seed=42,
        out_path=out_file,
    )
    assert out_file.exists()
    assert len(res_df) == 4  # 2 pairs * 2 metrics (rmse, nasa_score_mean)
    assert set(res_df["metric"]) == {"rmse_diff_a_minus_b", "nasa_mean_diff_a_minus_b"}


def test_run_bootstrap_test_metrics(tmp_path, monkeypatch):
    """Verify individual model test metric bootstrap calculations."""
    monkeypatch.setattr(config, "METRICS_DIR", tmp_path)

    rng = np.random.default_rng(42)
    n_engines = 15
    for sub in ["FD001"]:
        true_capped = rng.uniform(10, 125, size=n_engines)
        for m in ["ridge", "xgboost"]:
            df = pd.DataFrame({
                "unit_id": np.arange(1, n_engines + 1),
                "rul_true_capped": true_capped,
                "rul_pred": true_capped + rng.normal(0, 10, size=n_engines),
            })
            df.to_csv(tmp_path / f"test_predictions_{sub}_{m}.csv", index=False)

    out_file = tmp_path / "bootstrap_test_metrics.csv"
    res_df = seed_study.run_bootstrap_test_metrics(
        subsets=["FD001"],
        models_to_eval=["ridge", "xgboost"],
        n_resamples=100,
        seed=42,
        out_path=out_file,
    )
    assert out_file.exists()
    assert len(res_df) == 2  # 2 models evaluated
    assert "mae_ci_lower" in res_df.columns
    assert "rmse_ci_lower" in res_df.columns
    assert "nasa_mean_ci_lower" in res_df.columns


