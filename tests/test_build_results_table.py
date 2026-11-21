"""Tests for scripts/build_results_table.py."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from scripts import build_results_table
from src import config


def test_build_results_dataframe_structure() -> None:
    df = build_results_table.build_results_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 16  # 4 subsets * 4 models
    required_cols = [
        "subset",
        "model",
        "test_a_mae",
        "test_a_rmse",
        "test_a_r2",
        "test_a_nasa_mean",
        "test_b_mae",
        "test_b_rmse",
        "test_b_r2",
        "test_b_nasa_mean",
        "val_cut_rmse",
        "cv_oof_cut_rmse",
        "n_test_engines",
        "n_test_engines_above_cap",
        "sensors_kept",
        "features_kept",
        "cv_tolerance",
        "predeclared_selected_model",
        "lowest_test_rmse_model",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col} in results table"


def test_sample_counts_and_sensor_counts_per_subset() -> None:
    df = build_results_table.build_results_dataframe()
    expected = {
        "FD001": {"engines": 100, "sensors": 15, "features": 90, "selected": "random_forest"},
        "FD002": {"engines": 259, "sensors": 17, "features": 102, "selected": "ridge"},
        "FD003": {"engines": 100, "sensors": 16, "features": 96, "selected": "random_forest"},
        "FD004": {"engines": 248, "sensors": 17, "features": 102, "selected": "random_forest"},
    }
    for sub, exp in expected.items():
        sub_df = df[df["subset"] == sub]
        assert not sub_df.empty
        assert (sub_df["n_test_engines"] == exp["engines"]).all()
        assert (sub_df["sensors_kept"] == exp["sensors"]).all()
        assert (sub_df["features_kept"] == exp["features"]).all()
        assert (sub_df["predeclared_selected_model"] == exp["selected"]).all()
        assert (sub_df["lowest_test_rmse_model"] == "xgboost").all()


def test_format_markdown_table_contains_all_subsets() -> None:
    df = build_results_table.build_results_dataframe()
    md = build_results_table.format_markdown_table(df)
    for sub in config.VALID_SUBSETS:
        assert f"### {sub}" in md
        for m in ["dummy_mean", "ridge", "random_forest", "xgboost"]:
            assert m in md


def test_main_cli_execution(tmp_path: Path) -> None:
    code = build_results_table.main(["--output-dir", str(tmp_path)])
    assert code == 0
    csv_file = tmp_path / "results_all_subsets.csv"
    md_file = tmp_path / "results_all_subsets.md"
    assert csv_file.exists()
    assert md_file.exists()
    assert csv_file.stat().st_size > 0
    assert md_file.stat().st_size > 0
