"""Tests validating model artifacts, comparison reports, and multi-condition properties across all subsets."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config, data_loader, selection
from src.preprocessing import Preprocessor


@pytest.mark.parametrize("subset, expected_test_samples", [
    ("FD001", 100),
    ("FD002", 259),
    ("FD003", 100),
    ("FD004", 248),
])
def test_all_subsets_comparison_tables_and_sample_counts(subset: str, expected_test_samples: int) -> None:
    path = config.PROJECT_ROOT / "reports" / "metrics" / f"model_comparison_{subset}.csv"
    assert path.exists(), f"Missing model comparison file for {subset} in {path}"
    df = pd.read_csv(path)
    assert not df.empty
    test_rows = df[df["eval_unit"] == "test_last_window"]
    assert len(test_rows) >= 8  # 4 models * 2 protocols (A and B)
    for _, row in test_rows.iterrows():
        assert int(row["n_samples"]) == expected_test_samples


@pytest.mark.parametrize("subset, expected_sensors", [
    ("FD001", 15),
    ("FD002", 17),
    ("FD003", 16),
    ("FD004", 17),
])
def test_all_subsets_models_exist_and_load(subset: str, expected_sensors: int) -> None:
    expected_models = ["dummy_mean", "ridge", "xgboost", "random_forest"]
    model_dir = config.PROJECT_ROOT / "models" / subset
    for model_name in expected_models:
        model_path = model_dir / f"{model_name}.joblib"
        if model_name == "random_forest" and not model_path.exists():
            pytest.skip(
                f"{model_path.name} for {subset} is absent (excluded from compact ZIP by "
                "scripts/build_zip.py; rebuild with `python scripts/run_pipeline.py`)."
            )
        assert model_path.exists(), f"Model file {model_path} does not exist"
        artifact = joblib.load(model_path)
        assert artifact["subset"] == subset
        assert len(artifact["feature_cols"]) == expected_sensors
        assert artifact["window_size"] == 30
        assert artifact["rul_cap"] == 125


@pytest.mark.parametrize("subset, expected_default", [
    ("FD001", "random_forest"),
    ("FD002", "ridge"),
    ("FD003", "random_forest"),
    ("FD004", "random_forest"),
])
def test_all_subsets_selection_ranking_and_default(subset: str, expected_default: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    cfg = config.load_config()
    ranking = selection.rank_models(subset, cfg)
    assert not ranking.empty
    assert "model" in ranking.columns
    assert "val_cut_rmse" in ranking.columns
    default_model = selection.default_model_name(subset, cfg)
    assert default_model == expected_default
    reason = selection.default_model_reason(subset, cfg)
    assert expected_default in reason


@pytest.mark.parametrize("subset", ["FD002", "FD004"])
def test_multicondition_preprocessor_drops_expected_constant_sensors(subset: str) -> None:
    # Fast check with synthetic data matching 3 settings and 21 sensors
    rng = np.random.default_rng(42)
    n_rows = 600
    settings = rng.uniform(0, 100, (n_rows, 3))
    # Sensors 1, 5, 18, 19 constant
    sensors = rng.normal(50, 10, (n_rows, 21))
    sensors[:, [0, 4, 17, 18]] = 100.0  # 0-indexed: sensor_1, 5, 18, 19
    df = pd.DataFrame(
        np.column_stack([settings, sensors]),
        columns=list(data_loader.SETTING_COLS) + list(data_loader.SENSOR_COLS),
    )
    pre = Preprocessor(n_clusters=6, std_threshold=1e-6, seed=42).fit(df)
    assert set(pre.selected_sensors_) == set(data_loader.SENSOR_COLS) - {"sensor_1", "sensor_5", "sensor_18", "sensor_19"}
