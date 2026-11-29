"""Unit tests for the pure data access, transformation, and chart functions in app/streamlit_app.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import streamlit_app as app
from src import data_loader


# ---------------------------------------------------------------- formatting & display helpers
def test_rul_text_formatting():
    assert app.rul_text(0.0, 125.0) == "0.0"
    assert app.rul_text(42.26, 125.0) == "42.3"
    assert app.rul_text(124.96, 125.0) == "125.0"
    assert app.rul_text(125.0, 125.0) == ">= 125"
    assert app.rul_text(130.5, 125.0) == ">= 125"


def test_health_markdown():
    for health, col in [("Healthy", "green"), ("Warning", "orange"), ("Critical", "red")]:
        md = app.health_markdown(health)
        assert health in md
        assert f":{col}[" in md
    with pytest.raises(KeyError):
        app.health_markdown("UnknownStatus")


def test_degradation_frame():
    curve = pd.DataFrame({"cycle": [1, 2, 3], "rul_pred": [125.0, 120.0, 115.0]})
    df = app.degradation_frame(curve)
    assert list(df.columns) == ["predicted RUL (cycles)"]
    assert list(df.index) == [1, 2, 3]


def test_interpretation():
    thresholds = {"critical": 30, "warning": 60}
    healthy = app.interpretation(100.0, 125.0, "Healthy", thresholds)
    assert "Healthy" in healthy and "above 60" in healthy
    at_cap = app.interpretation(125.0, 125.0, "Healthy", thresholds)
    assert "at least 125" in at_cap
    warning = app.interpretation(45.0, 125.0, "Warning", thresholds)
    assert "Warning" in warning and "at or below 60" in warning
    critical = app.interpretation(20.0, 125.0, "Critical", thresholds)
    assert "Critical" in critical and "at or below 30" in critical


def test_accent_and_esc():
    assert isinstance(app.accent(0), str)
    assert app.accent(0) != ""
    assert app._esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"


# ---------------------------------------------------------------- signatures & table reading
def test_file_signature(tmp_path: Path):
    missing = tmp_path / "missing.csv"
    sig = app.file_signature(missing)
    assert sig == (str(missing), None, None)

    real = tmp_path / "real.csv"
    real.write_text("a,b\n1,2\n")
    sig2 = app.file_signature(real)
    assert sig2[0] == str(real)
    assert sig2[1] is not None
    assert sig2[2] > 0


def test_read_table(tmp_path: Path):
    missing = tmp_path / "nonexistent.csv"
    assert app._read_table(missing) is None

    corrupt = tmp_path / "corrupt.csv"
    corrupt.write_bytes(b"\x00\x01\x02\xff")
    # corrupted binary raises ValueError naming the file
    with pytest.raises(ValueError, match="corrupt.csv"):
        app._read_table(corrupt)

    valid = tmp_path / "valid.csv"
    valid.write_text("x,y\n10,20\n30,40\n")
    df = app._read_table(valid)
    assert df is not None and len(df) == 2


def test_check_safety():
    app._check("FD001", "ridge")
    with pytest.raises(ValueError, match="subset must be one of"):
        app._check("FD999", "ridge")
    with pytest.raises(ValueError, match="Invalid model name"):
        app._check("FD001", "../malicious;drop")


# ---------------------------------------------------------------- data transformations & statistics
def test_early_late_shares():
    empty_df = pd.DataFrame(columns=["error"])
    res_empty = app.early_late_shares(empty_df)
    assert res_empty["n"] == 0 and np.isnan(res_empty["early"])

    df = pd.DataFrame({"error": [-5.0, -2.0, 0.0, 3.0, 8.0]})
    res = app.early_late_shares(df)
    assert res["n"] == 5
    assert res["early"] == 0.4
    assert res["late"] == 0.4


def test_per_engine_errors():
    df = pd.DataFrame({
        "unit_id": [1, 1, 2, 2],
        "error": [-2.0, 4.0, 1.0, 1.0]
    })
    pe = app.per_engine_errors(df)
    assert len(pe) == 2
    assert "worst_abs_error" in pe.columns
    assert "mean_abs_error" in pe.columns


def test_near_failure():
    df = pd.DataFrame({"unit_id": [1, 2, 3], "y_true": [15.0, 30.0, 45.0], "y_pred": [14.0, 28.0, 42.0]})
    nf = app.near_failure(df, limit=30.0)
    assert len(nf) == 2
    assert (nf["y_true"] <= 30.0).all()


def test_unit_table():
    comp = pd.DataFrame({
        "eval_unit": ["test_last_window", "test_last_window", "val_cut"],
        "protocol": ["A", "B", "n/a"],
        "model": ["ridge", "ridge", "ridge"],
        "rmse": [15.0, 16.0, 14.0]
    })
    t_a = app.unit_table(comp, "test_last_window", "A")
    assert len(t_a) == 1 and t_a["protocol"].iloc[0] == "A"
    t_val = app.unit_table(comp, "val_cut")
    assert len(t_val) == 1
    with pytest.raises(ValueError, match="unit must be one of"):
        app.unit_table(comp, "invalid_unit")


def test_dataset_summary_and_schema():
    # synthetic engine frame with all required columns
    cycles = np.arange(1, 21)
    df = pd.DataFrame({
        "unit_id": np.full(20, 1),
        "cycle": cycles,
        "setting_1": np.zeros(20),
        "setting_2": np.zeros(20),
        "setting_3": np.full(20, 100.0),
    })
    for k in range(1, 22):
        df[f"sensor_{k}"] = 50.0 + k
    df["rul"] = 125.0 - cycles
    df["rul_uncapped"] = 150.0 - cycles

    summ = app.dataset_summary(df)
    assert summ["engines"] == 1
    assert summ["rows"] == 20
    assert summ["missing"] == 0
    assert summ["duplicate_rows"] == 0

    schema = app.schema_table(df)
    assert len(schema) == 26
    assert set(schema["role"].unique()) == {"identifier", "time (cycles)", "operating setting", "sensor"}

    eng = app.engine_stats(df)
    assert len(eng) == 1 and eng["lifetime_cycles"].iloc[0] == 20


def test_varying_and_constant_sensors():
    df = pd.DataFrame({"sensor_1": np.full(10, 50.0), "sensor_2": np.linspace(10, 20, 10)})
    for k in range(3, 22):
        df[f"sensor_{k}"] = 50.0
    varying = app.varying_sensors(df, threshold=1e-5)
    assert varying == ["sensor_2"]
    constant = app.constant_sensors(df, threshold=1e-5)
    assert "sensor_1" in constant and len(constant) == 20


def test_smoothed():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 1],
        "cycle": [1, 2, 3, 4],
        "sensor_2": [10.0, 20.0, 30.0, 40.0]
    })
    s1 = app.smoothed(df, ["sensor_2"], window=1)
    assert np.allclose(s1["sensor_2"], df["sensor_2"])

    s2 = app.smoothed(df, ["sensor_2"], window=2)
    # rolling mean with min_periods=1: [10, 15, 25, 35]
    expected = [10.0, 15.0, 25.0, 35.0]
    assert np.allclose(s2["sensor_2"], expected)


# ---------------------------------------------------------------- anti-leakage guarantee
def test_dashboard_data_functions_never_open_official_test_data(monkeypatch):
    """Ensure data functions in streamlit_app.py never call load_test or load_test_rul."""
    def forbidden(*args, **kwargs):
        raise AssertionError("CRITICAL LEAKAGE: Dashboard invoked official test loader!")

    monkeypatch.setattr(data_loader, "load_test", forbidden)
    monkeypatch.setattr(data_loader, "load_test_rul", forbidden)

    # Calling reading functions must not trigger test loaders
    _ = app.EVAL_UNITS
    _ = app.UNIT_LABELS
    _ = app.train_file("FD001")
    _ = app.quick_counts("FD001")
    _ = app.reports_signature("FD001")
    _ = app.saved_figures("FD001")
    _ = app.list_samples("FD001")
