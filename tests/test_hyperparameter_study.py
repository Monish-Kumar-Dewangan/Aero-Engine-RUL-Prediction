"""Unit tests for scripts/hyperparameter_study.py."""
from __future__ import annotations

from scripts import hyperparameter_study


def test_candidate_params_generation() -> None:
    grid = {
        "learning_rate": [0.02, 0.05],
        "max_depth": [3, 5],
    }
    # n_iter=2 with total combos=4
    from src.train import _candidate_params
    combos = _candidate_params(grid, n_iter=2, seed=42)
    assert len(combos) == 2
    for c in combos:
        assert c["learning_rate"] in [0.02, 0.05]
        assert c["max_depth"] in [3, 5]


def test_print_markdown_summary(capsys) -> None:
    import pandas as pd
    df = pd.DataFrame([{
        "model": "xgboost",
        "variant": "default",
        "params": "{'max_depth': 5}",
        "val_cut_rmse": 13.73,
        "val_diff_vs_default": 0.0,
        "cv_cut_rmse_mean": 13.63,
        "cv_cut_rmse_std": 1.28,
        "cv_diff_vs_default": 0.0,
        "beats_cv_noise": False,
    }])
    hyperparameter_study.print_markdown_summary(df)
    captured = capsys.readouterr()
    assert "HYPERPARAMETER TUNING SUMMARY" in captured.out
    assert "xgboost" in captured.out
