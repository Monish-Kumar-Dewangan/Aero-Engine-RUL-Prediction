"""Unit tests for scripts/selection_rule_audit.py."""
from __future__ import annotations

import pytest

from scripts import selection_rule_audit
from src import config


def test_audit_subset_selection(small_cfg, monkeypatch: pytest.MonkeyPatch):
    """Verify audit_subset_selection reproduces expected v1 choices on saved summaries."""
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    audit_fd001 = selection_rule_audit.audit_subset_selection("FD001", small_cfg)
    assert audit_fd001["chosen_model"] == "random_forest"
    assert audit_fd001["test_best_model"] == "xgboost"
    assert audit_fd001["n_val_engines"] == 20
    assert audit_fd001["n_val_cuts"] == 600

    audit_fd002 = selection_rule_audit.audit_subset_selection("FD002", small_cfg)
    assert audit_fd002["chosen_model"] == "ridge"
    assert audit_fd002["test_best_model"] == "xgboost"
    assert audit_fd002["n_val_engines"] == 52
    assert audit_fd002["n_val_cuts"] == 1560
    assert audit_fd002["val_rmse_gap"] > 0
    assert audit_fd002["test_rmse_gap"] > 0


def test_run_val_pool_bootstrap_structure(monkeypatch: pytest.MonkeyPatch):
    """Verify engine-level validation-cut bootstrap output structure and CI validity."""
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    boot_df = selection_rule_audit.run_val_pool_bootstrap(
        "FD001",
        models=["random_forest", "xgboost"],
        n_resamples=100,
        seed=42,
    )
    assert not boot_df.empty
    row = boot_df.iloc[0]
    assert row["comparison"] == "random_forest_vs_xgboost"
    assert row["ci_lower"] <= row["ci_upper"]
    assert "spans_zero" in row
    assert row["n_val_engines"] == 20
    assert row["n_val_cuts"] == 600
