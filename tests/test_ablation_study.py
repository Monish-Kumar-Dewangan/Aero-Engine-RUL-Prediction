"""Unit tests for scripts/ablation_study.py."""
from __future__ import annotations

import pandas as pd

from scripts import ablation_study


def test_print_markdown_summary(capsys) -> None:
    df = pd.DataFrame([{
        "subset": "FD001",
        "dimension": "rul_cap",
        "variant": "125",
        "model": "xgboost",
        "rul_cap": 125,
        "window_size": 30,
        "feature_set": "v1",
        "n_features": 90,
        "val_cut_rmse_protA": 13.73,
        "val_cut_rmse_protB": 19.50,
        "val_near_mae": 11.20,
        "cv_cut_rmse_mean": 13.63,
        "cv_cut_rmse_std": 1.28,
        "cv_cut_rmse_protB": 19.80,
        "cv_near_mae": 11.45,
    }])
    ablation_study.print_markdown_summary(df)
    captured = capsys.readouterr()
    assert "ABLATION STUDY SUMMARY" in captured.out
    assert "rul_cap" in captured.out
    assert "xgboost" in captured.out
