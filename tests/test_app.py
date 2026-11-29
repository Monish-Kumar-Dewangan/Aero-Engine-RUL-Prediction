"""Tests for app/streamlit_app.py using Streamlit AppTest and pytest."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import streamlit_app as app  # noqa: E402
from src import config, data_loader, predict  # noqa: E402

APP_FILE = str(Path(app.__file__))


# ================================================================ 1. One-file rule test
def test_app_folder_contains_exactly_one_py_file():
    """Rule mandatory check: app/ must contain exactly ONE python file: streamlit_app.py."""
    app_folder = config.PROJECT_ROOT / "app"
    py_files = sorted(app_folder.glob("*.py"))
    assert len(py_files) == 1, f"app/ must contain exactly 1 .py file, found {len(py_files)}: {[f.name for f in py_files]}"
    assert py_files[0].name == "streamlit_app.py"


# ================================================================ 2. AppTest navigation & smoke tests
def test_dashboard_runs_default_page_without_exception():
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_sidebar_contains_navigation_and_global_controls():
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    # Global controls selectbox for subset is present
    assert len(at.sidebar.selectbox) >= 1
    # Check disclaimer in sidebar caption
    captions = [c.value for c in at.sidebar.caption]
    assert any("Research / decision-support prototype" in c for c in captions)


def test_subset_change_in_sidebar():
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    # Change subset across all 4 subsets in options
    subsets = at.sidebar.selectbox[0].options
    assert set(config.VALID_SUBSETS).issubset(set(subsets)), f"Expected all subsets in options, got {subsets}"
    for sub in config.VALID_SUBSETS:
        at.sidebar.selectbox[0].select(sub).run()
        assert not at.exception, f"App crashed when selecting subset {sub}: {[e.value for e in at.exception]}"


# ================================================================ 3. Page function isolation tests
@pytest.fixture()
def mock_ctx(small_cfg):
    return {
        "subset": "FD001",
        "models": ["dummy_mean", "ridge", "random_forest", "xgboost"],
        "model": "random_forest",
        "default": "random_forest",
        "reason": "Predeclared rule selected random_forest",
        "cfg": small_cfg,
    }


def test_all_8_pages_render_without_unhandled_crash(mock_ctx, monkeypatch):
    """Smoke test: execute each page function directly with mock context."""
    # Ensure test loaders raise if invoked
    def leak_guard(*a, **k):
        raise RuntimeError("LEAKAGE: test data accessed!")
    monkeypatch.setattr(data_loader, "load_test", leak_guard)
    monkeypatch.setattr(data_loader, "load_test_rul", leak_guard)

    app.build_navigation(mock_ctx)

    # All 8 pages
    pages = [
        app.page_overview,
        app.page_predict,
        app.page_dataset,
        app.page_eda,
        app.page_preprocessing,
        app.page_performance,
        app.page_diagnostics,
        app.page_methodology,
    ]
    for page in pages:
        try:
            page(mock_ctx)
        except Exception as e:
            pytest.fail(f"Page {page.__name__} raised unhandled exception: {e}")


def test_no_trained_model_message():
    ctx = {
        "subset": "FD002",
        "models": [],
        "model": None,
        "default": None,
        "reason": None,
        "cfg": config.load_config(),
    }
    art, msg = app.artifact_for(ctx)
    assert art is None
    assert "no trained model" in msg.lower()


# ================================================================ 4. Predict RUL inputs & edge cases
def _make_sample_csv(cycles: int = 40, unit: int = 1, reorder: bool = False, header: bool = True) -> io.StringIO:
    data = []
    cols = list(data_loader.ALL_COLS)
    for c in range(1, cycles + 1):
        row = [unit, c, 0.0, 0.0, 100.0] + [50.0 + k + c * 0.1 for k in range(1, 22)]
        data.append(row)
    df = pd.DataFrame(data, columns=cols)
    if reorder:
        df = df[list(reversed(cols))]
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=header)
    buf.seek(0)
    return buf


def test_predict_input_valid_csv():
    buf = _make_sample_csv(cycles=40)
    df = predict.read_engine_csv(buf)
    assert len(df) == 40
    assert list(df.columns) == list(data_loader.ALL_COLS)


def test_predict_input_reordered_header():
    buf = _make_sample_csv(cycles=35, reorder=True)
    df = predict.read_engine_csv(buf)
    assert len(df) == 35
    assert list(df.columns) == list(data_loader.ALL_COLS)


def test_predict_input_headerless_csv():
    buf = _make_sample_csv(cycles=30, header=False)
    df = predict.read_engine_csv(buf)
    assert len(df) == 30
    assert list(df.columns) == list(data_loader.ALL_COLS)


def test_predict_input_invalid_csv_error_without_traceback():
    corrupt = io.StringIO("some,bad,text,only\n1,2,3,4\n")
    with pytest.raises(ValueError, match="columns"):
        predict.read_engine_csv(corrupt)


def test_predict_short_history_warning(mock_ctx):
    import joblib
    short_df = _make_sample_csv(cycles=10)
    df = predict.read_engine_csv(short_df)
    real_artifact_path = config.PROJECT_ROOT / "models" / "FD001" / "random_forest.joblib"
    if real_artifact_path.exists():
        artifact = joblib.load(real_artifact_path)
        res = predict.predict_latest(artifact, df, mock_ctx["cfg"]["health_thresholds"])
        assert res["short_history"] is True
        assert res["cycle"] == 10


def test_sample_context_synthetic_and_official():
    synthetic_entry = {"source": "synthetic", "unit_id": 99}
    label = app._input_label(synthetic_entry)
    assert "synthetic" in label

    official_entry = {"source": "official_test", "unit_id": 1, "rul_true_capped": 112.0}
    label_off = app._input_label(official_entry)
    assert "official test" in label_off


def test_signature_changes_when_input_or_model_changes():
    buf1 = io.StringIO("unit_id,cycle,setting_1,setting_2,setting_3," + ",".join(f"sensor_{i}" for i in range(1, 22)) + "\n" +
                       "1,1,0,0,100," + ",".join("50" for _ in range(21)) + "\n")
    sig1 = app._input_signature(buf1, None)
    buf2 = io.StringIO("unit_id,cycle,setting_1,setting_2,setting_3," + ",".join(f"sensor_{i}" for i in range(1, 22)) + "\n" +
                       "1,1,0,0,100," + ",".join("99" for _ in range(21)) + "\n")
    sig2 = app._input_signature(buf2, None)
    assert sig1 != sig2


# ================================================================ 5. Evaluation & comparison tables
def test_protocol_a_and_b_views_and_units():
    comp = app.model_comparison("FD001")
    if comp is not None:
        t_a = app.unit_table(comp, "test_last_window", "A")
        assert not t_a.empty
        assert (t_a["protocol"] == "A").all()

        t_b = app.unit_table(comp, "test_last_window", "B")
        assert not t_b.empty
        assert (t_b["protocol"] == "B").all()

        for unit in app.EVAL_UNITS:
            u_df = app.unit_table(comp, unit)
            assert not u_df.empty, f"Expected rows for unit {unit}"


def test_missing_or_corrupt_report_handled_gracefully():
    # Calling comparison_for on non-existent or un-computed report handles gracefully
    comp, err = app.comparison_for("FD004")
    assert comp is None or isinstance(comp, pd.DataFrame)


def test_all_four_subsets_have_comparison_reports(monkeypatch):
    """Confirm all four subsets have valid model_comparison reports accessible via app."""
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    for sub in config.VALID_SUBSETS:
        comp, err = app.comparison_for(sub)
        assert err is None, f"Expected comparison for {sub}, got error: {err}"
        assert isinstance(comp, pd.DataFrame), f"Expected DataFrame for {sub}, got {type(comp)}"
        assert not comp.empty, f"Comparison table for {sub} is empty"
        assert len(comp[comp["eval_unit"] == "test_last_window"]) >= 8


# ================================================================ 6. Part 4 Trust, Explainability & Banner Tests
def test_subset_evidence_status_banner_values():
    assert app.subset_evidence_status("FD001")[0] == "EXPLORATORY"
    assert app.subset_evidence_status("FD003")[0] == "EXPLORATORY"
    assert app.subset_evidence_status("FD002")[0] == "CONFIRMATORY"
    assert app.subset_evidence_status("FD004")[0] == "CONFIRMATORY"


def test_apptest_overview_banner_and_dual_selection_note(monkeypatch):
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    monkeypatch.setattr(config, "MODELS_DIR", config.PROJECT_ROOT / "models")
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "SIMULATED DATA" in md_text
    assert "not</b> a certified maintenance system" in md_text
    assert "EXPLORATORY" in md_text

    # Switch to FD002 (Confirmatory, and predeclared ridge differs from lowest-test xgboost)
    if (config.PROJECT_ROOT / "reports" / "metrics" / "model_comparison_FD002.csv").is_file():
        at.sidebar.selectbox[0].select("FD002").run()
        assert not at.exception
        md_fd002 = "\n".join(m.value for m in at.markdown)
        assert "FD002: CONFIRMATORY" in md_fd002
        assert "Predeclared Choice" in md_fd002
        assert "Lowest Official-Test RMSE Model" in md_fd002
        assert "ridge" in md_fd002 and "xgboost" in md_fd002


def test_dual_selection_info_never_hides_difference(monkeypatch):
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    comp, _ = app.comparison_for("FD002")
    if comp is not None:
        info = app.dual_selection_info(comp, "ridge")
        assert info is not None
        assert info["predeclared_model"] == "ridge"
        assert info["lowest_test_model"] == "xgboost"
        assert info["differs"] is True


def test_degradation_curve_with_conformal_bands():
    cycles = [1, 2, 3, 4, 5]
    preds = [100.0, 95.0, 90.0, 85.0, 80.0]
    lo80, hi80 = [80.0] * 5, [120.0] * 5
    lo90, hi90 = [70.0] * 5, [125.0] * 5
    fig = app.degradation_curve(cycles, preds, 125.0, {"critical": 25, "warning": 50},
                                lo80=lo80, hi80=hi80, lo90=lo90, hi90=hi90)
    assert fig is not None
    # Two fill_between bands plus 3 background health bands -> >= 5 collections/patches
    assert len(fig.axes[0].collections) >= 2


def test_predict_with_intervals_and_importance(monkeypatch):
    real_model_path = config.PROJECT_ROOT / "models" / "FD001" / "random_forest.joblib"
    real_oof_path = config.PROJECT_ROOT / "reports" / "metrics" / "oof_cut_FD001_random_forest.csv"
    if not (real_model_path.is_file() and real_oof_path.is_file()):
        pytest.skip(
            "FD001 random_forest.joblib or oof_cut artifact is absent (random_forest.joblib is "
            "excluded from compact ZIP by scripts/build_zip.py; rebuild with `python scripts/run_pipeline.py`)."
        )
    monkeypatch.setattr(config, "METRICS_DIR", config.PROJECT_ROOT / "reports" / "metrics")
    monkeypatch.setattr(config, "MODELS_DIR", config.PROJECT_ROOT / "models")
    artifact = predict.load_artifact("FD001", "random_forest")
    df = predict.read_engine_csv(_make_sample_csv(cycles=40))
    res = predict.predict_with_intervals(artifact, df)
    assert "intervals" in res and res["intervals"]
    iv = res["intervals"]
    assert 0.0 <= iv["lo90"] <= iv["lo80"] <= res["rul_pred"] <= iv["hi80"] <= iv["hi90"] <= artifact["rul_cap"]
    imp = predict.get_sensor_importance("FD001", "random_forest")
    if (config.PROJECT_ROOT / "reports" / "extra" / "permutation_importance_FD001_random_forest.csv").is_file():
        assert imp is not None and not imp.empty
        assert "sensor" in imp.columns and "importance_mean" in imp.columns
