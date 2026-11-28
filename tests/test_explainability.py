"""Unit tests for sensor group permutation importance in scripts/explainability_study.py."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from scripts import explainability_study


def test_group_permutation_importance_on_synthetic_data() -> None:
    rng = np.random.default_rng(42)
    n_samples = 200

    # Two sensors: sensor_2 (has signal), sensor_6 (pure noise)
    # Each sensor has 2 features: mean, last
    s2_mean = rng.normal(10, 2, size=n_samples)
    s2_last = s2_mean + rng.normal(0, 0.5, size=n_samples)
    s6_mean = rng.normal(0, 1, size=n_samples)
    s6_last = rng.normal(0, 1, size=n_samples)

    X = np.column_stack([s2_mean, s2_last, s6_mean, s6_last])
    # Target RUL depends strongly on s2, not s6
    y = 5.0 * s2_mean + 3.0 * s2_last + rng.normal(0, 1, size=n_samples)

    model = Ridge().fit(X, y)
    feature_names = ["sensor_2_mean", "sensor_2_last", "sensor_6_mean", "sensor_6_last"]
    selected_sensors = ["sensor_2", "sensor_6"]

    imp_df = explainability_study.compute_group_permutation_importance(
        model=model,
        X_val=X,
        y_val=y,
        feature_names=feature_names,
        selected_sensors=selected_sensors,
        n_repeats=5,
        seed=42,
    )

    assert len(imp_df) == 2
    top_sensor = imp_df.iloc[0]["sensor"]
    assert top_sensor == "sensor_2", f"Expected sensor_2 to be top, got {top_sensor}"
    assert imp_df.iloc[0]["importance_mean"] > imp_df.iloc[1]["importance_mean"]


def test_plot_permutation_importance(tmp_path) -> None:
    imp_df = explainability_study.compute_group_permutation_importance(
        model=Ridge().fit([[1, 2], [3, 4]], [10, 20]),
        X_val=np.array([[1.0, 2.0], [3.0, 4.0]]),
        y_val=np.array([10.0, 20.0]),
        feature_names=["sensor_2_mean", "sensor_2_last"],
        selected_sensors=["sensor_2"],
        n_repeats=2,
    )
    out_png = tmp_path / "importance.png"
    explainability_study.plot_permutation_importance(imp_df, "Test Title", out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


def test_explainability_study_has_no_test_data_leakage() -> None:
    script_text = Path(explainability_study.__file__).read_text(encoding="utf-8")
    assert not re.search(r"load_test", script_text), "explainability_study.py must never call load_test"
