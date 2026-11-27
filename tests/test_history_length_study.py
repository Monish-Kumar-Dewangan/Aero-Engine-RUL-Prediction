"""Tests for scripts/history_length_study.py."""
from __future__ import annotations

import pytest

from scripts import history_length_study
from src import config


@pytest.fixture()
def synthetic_trained_model(make_raw_files, small_cfg, monkeypatch, tmp_path):
    """Create a minimal trained model artifact for testing."""
    _ = make_raw_files("FD001", n_train=10, n_test=4, seed=0)
    models_dir = tmp_path / "models"
    metrics_dir = tmp_path / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "METRICS_DIR", metrics_dir)

    # Train a quick ridge model
    from src import train
    train.train_final("FD001", "ridge", small_cfg)
    return "ridge"


def test_compute_history_length_error_synthetic(synthetic_trained_model, small_cfg):
    """Verify history length error calculation runs cleanly and returns valid metrics."""
    df_results = history_length_study.compute_history_length_curve(
        subset="FD001",
        model_name="ridge",
        cfg=small_cfg,
        step_size=5,
    )
    assert not df_results.empty
    assert "history_length" in df_results.columns
    assert "n_engines" in df_results.columns
    assert "rmse" in df_results.columns
    assert "mae" in df_results.columns
    assert "mean_error" in df_results.columns
    assert (df_results["n_engines"] > 0).all()
