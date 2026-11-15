"""Tests for src/predict.py (synthetic engines; real artifacts are built with train.train_final).

The most important test is "no train/serve skew": predicting an engine prefix must give exactly the
numbers that the training-time path (Preprocessor + build_dataset + model.predict) gives for the same cycles.
"""
from __future__ import annotations

import io
import logging
import shutil

import numpy as np
import pandas as pd
import pytest

from src import config, data_loader, features, predict, selection, train

TH = {"critical": 30, "warning": 60}  # the health thresholds used in the tests


# ---------------------------------------------------------------- helpers
@pytest.fixture()
def artifact(small_cfg: dict, raw_files: dict) -> dict:
    """A real fitted ridge artifact (plus an xgboost one on disk) built with the training code."""
    train.train_final("FD001", "ridge", small_cfg)
    train.train_final("FD001", "xgboost", small_cfg, n_estimators=20)
    return predict.load_artifact("FD001", "ridge")


def _engine(unit_id: int = 1, n_rows: int | None = None) -> pd.DataFrame:
    """One synthetic training engine (all 26 columns), optionally only its first n_rows cycles."""
    frame = data_loader.load_train("FD001")
    frame = frame[frame["unit_id"] == unit_id]
    return frame if n_rows is None else frame.iloc[:n_rows]


def _as_text(frame: pd.DataFrame, sep: str = " ", header: bool = False, trailing: bool = False) -> str:
    """Write a frame as text the way a user's file might look."""
    lines = [sep.join(frame.columns)] if header else []
    for row in frame.itertuples(index=False):
        lines.append(sep.join(str(value) for value in row) + (sep if trailing else ""))
    return "\n".join(lines) + "\n"


class _FixedModel:
    """A stand-in model that returns chosen values, so clipping can be tested exactly."""

    def __init__(self, values) -> None:
        self.values = np.asarray(values, dtype=float)

    def predict(self, x) -> np.ndarray:
        return np.resize(self.values, len(x))


# ---------------------------------------------------------------- constants and model listing
def test_required_columns_are_the_26_file_columns() -> None:
    assert predict.REQUIRED_COLUMNS == data_loader.ALL_COLS
    assert len(predict.REQUIRED_COLUMNS) == 26


def test_available_models_are_listed_simplest_first_with_unknown_names_last(artifact: dict, small_cfg: dict) -> None:
    assert predict.list_available_models("FD001") == ["ridge", "xgboost"]
    for name in ("random_forest", "dummy_mean"):
        train.train_final("FD001", name, small_cfg)
    shutil.copy(config.MODELS_DIR / "FD001" / "ridge.joblib", config.MODELS_DIR / "FD001" / "aaa_extra.joblib")
    assert predict.list_available_models("FD001") == ["ridge", "random_forest", "xgboost", "dummy_mean", "aaa_extra"]


def test_no_models_means_an_empty_list_and_a_bad_subset_is_an_error() -> None:
    assert predict.list_available_models("FD002") == []
    with pytest.raises(ValueError, match="subset"):
        predict.list_available_models("FD9")


def test_best_model_name_is_none_until_something_is_trained(small_cfg: dict, raw_files: dict) -> None:
    assert predict.best_model_name("FD001") is None
    assert "No trained models" in predict.default_model_reason("FD001")


def test_best_model_name_and_reason_come_from_selection(small_cfg: dict, raw_files: dict) -> None:
    train.train_model("FD001", "ridge", small_cfg)
    train.train_model("FD001", "xgboost", small_cfg)
    cfg = config.load_config()
    chosen = predict.best_model_name("FD001")
    assert chosen is not None and chosen == selection.default_model_name("FD001", cfg)
    assert predict.default_model_reason("FD001") == selection.default_model_reason("FD001", cfg)


# ---------------------------------------------------------------- load_artifact
def test_load_artifact_returns_the_saved_dict(artifact: dict) -> None:
    assert set(predict.REQUIRED_ARTIFACT_KEYS) <= set(artifact)
    assert (artifact["subset"], artifact["model_name"]) == ("FD001", "ridge")


def test_missing_artifact_points_to_the_training_command(artifact: dict) -> None:
    with pytest.raises(FileNotFoundError, match=r"python -m src\.train"):
        predict.load_artifact("FD001", "random_forest")


def test_model_names_that_could_escape_the_models_folder_are_refused(artifact: dict) -> None:
    for bad in ("../x", "a/b", "", "ridge.joblib"):
        with pytest.raises(ValueError, match="Invalid model name"):
            predict.load_artifact("FD001", bad)


def test_a_renamed_artifact_is_detected(artifact: dict) -> None:
    shutil.copy(config.MODELS_DIR / "FD001" / "ridge.joblib", config.MODELS_DIR / "FD001" / "xgboost.joblib")
    with pytest.raises(ValueError, match="holds model 'ridge'"):
        predict.load_artifact("FD001", "xgboost")


def test_a_corrupt_artifact_gives_a_readable_error(artifact: dict) -> None:
    (config.MODELS_DIR / "FD001" / "bad.joblib").write_bytes(b"garbage")
    with pytest.raises(ValueError, match="Could not read"):
        predict.load_artifact("FD001", "bad")


def test_prediction_functions_reject_an_incomplete_artifact(artifact: dict) -> None:
    with pytest.raises(ValueError, match="missing key"):
        predict.predict_engine({"model": 1}, _engine(1))
    with pytest.raises(ValueError, match="dict"):
        predict.predict_latest("not a dict", _engine(1))


# ---------------------------------------------------------------- validate_engine_df: accepted input
def test_validate_returns_the_engine_sorted_by_cycle(raw_files: dict) -> None:
    shuffled = _engine(1).sample(frac=1, random_state=0)
    result = predict.validate_engine_df(shuffled)
    assert result["cycle"].is_monotonic_increasing and list(result.columns) == predict.REQUIRED_COLUMNS
    assert result["unit_id"].dtype == np.int64 and result["cycle"].dtype == np.int64


def test_validate_accepts_named_columns_in_any_order_and_unnamed_columns_by_position(raw_files: dict) -> None:
    frame = _engine(1)
    assert list(predict.validate_engine_df(frame[list(reversed(frame.columns))]).columns) == predict.REQUIRED_COLUMNS
    renamed = frame.copy()
    renamed.columns = [f"c{i}" for i in range(26)]
    pd.testing.assert_frame_equal(predict.validate_engine_df(renamed), predict.validate_engine_df(frame))


def test_validate_drops_a_header_row_that_was_read_as_data(raw_files: dict) -> None:
    frame = _engine(1)
    as_data = pd.read_csv(io.StringIO(_as_text(frame, ",", header=True)), header=None)  # header is row 0
    assert len(predict.validate_engine_df(as_data)) == len(frame)


def test_validate_is_idempotent(raw_files: dict) -> None:
    once = predict.validate_engine_df(_engine(1))
    pd.testing.assert_frame_equal(predict.validate_engine_df(once), once)


def test_non_consecutive_cycles_are_accepted_with_a_warning(raw_files: dict, caplog: pytest.LogCaptureFixture) -> None:
    frame = _engine(1)
    predict.validate_engine_df(frame)
    assert "not consecutive" not in caplog.text
    result = predict.validate_engine_df(frame[frame["cycle"] != 5])
    assert len(result) == len(frame) - 1 and "not consecutive" in caplog.text


# ---------------------------------------------------------------- validate_engine_df: rejected input
@pytest.mark.parametrize(("break_it", "message"), [
    (lambda d: d.iloc[:0], "no rows"),
    (lambda d: d.iloc[:, :25], "found 25"),
    (lambda d: d.assign(extra=1.0), "found 27"),
    (lambda d: d.astype(object).assign(sensor_3="abc"), "Non-numeric value 'abc' in column 'sensor_3'"),
    (lambda d: d.assign(sensor_4=np.nan), "Missing values.*sensor_4"),
    (lambda d: d.assign(sensor_5=np.inf), "Infinite.*sensor_5"),
    (lambda d: d.assign(unit_id=[1] * (len(d) - 1) + [2]), "ONE engine"),
    (lambda d: d.assign(cycle=[1] * len(d)), "Duplicate cycle"),
    (lambda d: d.assign(cycle=d["cycle"] + 0.5), "whole numbers"),
    (lambda d: d.assign(unit_id=d["unit_id"] + 0.5), "whole numbers"),
    (lambda d: d.assign(cycle=d["cycle"] - 1), "positive"),
], ids=["no-rows", "25-cols", "27-cols", "text", "nan", "inf", "two-engines", "duplicates", "fractional-cycle",
        "fractional-unit", "cycle-zero"])
def test_validate_rejects_bad_input_with_a_specific_message(raw_files: dict, break_it, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        predict.validate_engine_df(break_it(_engine(1)))


def test_validate_rejects_a_header_without_rows_and_a_non_table(raw_files: dict) -> None:
    with pytest.raises(ValueError, match="header but no rows"):
        predict.validate_engine_df(pd.DataFrame([predict.REQUIRED_COLUMNS]))
    with pytest.raises(ValueError, match="table"):
        predict.validate_engine_df([[1, 2, 3]])  # type: ignore[arg-type]


# ---------------------------------------------------------------- read_engine_csv
@pytest.mark.parametrize(("sep", "header", "trailing"), [
    (" ", False, True),    # the raw C-MAPSS layout: spaces, no header, trailing space
    (" ", True, False), (",", True, False), (",", False, False), (";", True, False), ("\t", False, False),
], ids=["raw-space", "space-header", "comma-header", "comma", "semicolon-header", "tab"])
def test_read_engine_csv_accepts_the_common_formats(tmp_path, raw_files: dict, sep: str, header: bool,
                                                    trailing: bool) -> None:
    frame = _engine(2)
    path = tmp_path / "engine.csv"
    path.write_text(_as_text(frame, sep, header, trailing), encoding="utf-8")
    expected = predict.validate_engine_df(frame)
    pd.testing.assert_frame_equal(predict.read_engine_csv(path), expected, check_exact=False, rtol=1e-9)


def test_read_engine_csv_accepts_an_uploaded_file_object_and_leaves_it_reusable(raw_files: dict) -> None:
    upload = io.BytesIO(_as_text(_engine(2), ",", header=True).encode("utf-8"))
    first = predict.read_engine_csv(upload)
    assert upload.tell() == 0  # the pointer was rewound, so the same upload can be read again
    pd.testing.assert_frame_equal(first, predict.read_engine_csv(upload))


def test_read_engine_csv_handles_a_byte_order_mark_and_blank_lines(tmp_path, raw_files: dict) -> None:
    text = "\n" + _as_text(_engine(1), ",", header=True) + "\n\n"
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert len(predict.read_engine_csv(path)) == len(_engine(1))


def test_read_engine_csv_error_messages(tmp_path, raw_files: dict) -> None:
    def write(name: str, content: str | bytes):
        path = tmp_path / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return path

    with pytest.raises(FileNotFoundError, match="File not found"):
        predict.read_engine_csv(tmp_path / "nope.csv")
    with pytest.raises(ValueError, match="empty"):
        predict.read_engine_csv(write("empty.csv", "\n  \n"))
    with pytest.raises(ValueError, match="UTF-8"):
        predict.read_engine_csv(write("binary.csv", b"\xff\xfe\x00\x01"))
    with pytest.raises(ValueError, match="Line 2 has 2 values but line 1 has 3"):
        predict.read_engine_csv(write("ragged.csv", "1 2 3\n1 2\n"))
    with pytest.raises(ValueError, match="found 3"):
        predict.read_engine_csv(write("short.csv", "1 2 3\n"))


def test_read_engine_csv_treats_an_empty_comma_cell_as_a_missing_value(tmp_path, raw_files: dict) -> None:
    lines = _as_text(_engine(1, 5), ",").splitlines()
    cells = lines[0].split(",")
    cells[5] = ""
    lines[0] = ",".join(cells)
    path = tmp_path / "gap.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing values"):
        predict.read_engine_csv(path)


# ---------------------------------------------------------------- the key test: no train/serve skew
def test_prediction_equals_the_training_time_path_for_every_prefix(artifact: dict) -> None:
    full = _engine(3)
    served = predict.predict_engine(artifact, full)
    assert list(served.columns) == ["cycle", "rul_raw", "rul_pred"] and len(served) == len(full)
    assert served["cycle"].tolist() == full["cycle"].tolist()

    # The training-time path, written out step by step without going through predict.py.
    transformed = artifact["preprocessor"].transform(full)
    x, _, _, _ = features.build_dataset(transformed, artifact["feature_cols"], artifact["window_size"],
                                        flat=artifact["flat"])
    np.testing.assert_allclose(served["rul_raw"], artifact["model"].predict(x))

    for cut in (3, 8, 9, 20, len(full) - 1):  # before, at and after the window size (8)
        prefix = predict.predict_engine(artifact, full.iloc[:cut])
        assert len(prefix) == cut
        np.testing.assert_allclose(prefix["rul_raw"], served["rul_raw"].iloc[:cut], rtol=1e-9)
        latest = predict.predict_latest(artifact, full.iloc[:cut], TH)
        assert latest["cycle"] == cut
        assert latest["rul_raw"] == pytest.approx(served["rul_raw"].iloc[cut - 1], rel=1e-9)


def test_row_order_of_the_upload_does_not_matter(artifact: dict) -> None:
    ordered = predict.predict_engine(artifact, _engine(2))
    shuffled = predict.predict_engine(artifact, _engine(2).sample(frac=1, random_state=3))
    pd.testing.assert_frame_equal(ordered, shuffled)


def test_csv_header_order_is_used_to_map_values(artifact: dict, tmp_path) -> None:
    engine = _engine(2).iloc[:12]
    order = list(reversed(predict.REQUIRED_COLUMNS))
    path = tmp_path / "reordered.csv"
    engine[order].to_csv(path, index=False)
    parsed = predict.read_engine_csv(path)
    pd.testing.assert_frame_equal(parsed, engine.reset_index(drop=True))
    np.testing.assert_allclose(predict.predict_engine(artifact, parsed)["rul_raw"],
                               predict.predict_engine(artifact, engine)["rul_raw"])


def test_predict_engine_does_not_change_its_input(artifact: dict) -> None:
    frame = _engine(1)
    snapshot = frame.copy(deep=True)
    predict.predict_engine(artifact, frame)
    pd.testing.assert_frame_equal(frame, snapshot)


# ---------------------------------------------------------------- predict_latest, clipping, health
def test_predict_latest_returns_the_documented_keys_and_types(artifact: dict) -> None:
    latest = predict.predict_latest(artifact, _engine(1, 10), TH)
    assert set(latest) == {"cycle", "rul_raw", "rul_pred", "health", "short_history"}
    assert isinstance(latest["cycle"], int) and isinstance(latest["short_history"], bool)
    assert isinstance(latest["rul_raw"], float) and isinstance(latest["rul_pred"], float)
    assert latest["health"] in ("Healthy", "Warning", "Critical")


def test_short_history_is_true_only_when_fewer_than_window_size_cycles_were_given(artifact: dict) -> None:
    window = artifact["window_size"]  # 8 in the test configuration
    flags = {rows: predict.predict_latest(artifact, _engine(1, rows), TH)["short_history"]
             for rows in (1, window - 1, window, window + 1)}
    assert flags == {1: True, window - 1: True, window: False, window + 1: False}


def test_predict_latest_uses_the_config_thresholds_unless_given(artifact: dict) -> None:
    always_critical = {"critical": 1000, "warning": 2000}
    assert predict.predict_latest(artifact, _engine(1, 10), always_critical)["health"] == "Critical"
    from_config = predict.predict_latest(artifact, _engine(1, 10))
    expected = predict.health_status(from_config["rul_pred"], config.load_config()["health_thresholds"])
    assert from_config["health"] == expected


def test_clipping_is_exactly_zero_to_cap_in_both_functions(artifact: dict) -> None:
    cap = artifact["rul_cap"]
    raw_values = [-10, -0.5, 0, 3, cap - 1, cap, cap + 0.5, cap + 80]
    stub = dict(artifact, model=_FixedModel(raw_values))
    table = predict.predict_engine(stub, _engine(1, 8))
    np.testing.assert_array_equal(table["rul_raw"], raw_values)
    np.testing.assert_array_equal(table["rul_pred"], [0, 0, 0, 3, cap - 1, cap, cap, cap])
    for raw, expected in ((-3.0, 0.0), (-0.5, 0.0), (cap - 5.0, cap - 5.0), (cap + 7.0, float(cap))):
        latest = predict.predict_latest(dict(artifact, model=_FixedModel([raw])), _engine(1, 8), TH)
        assert latest["rul_raw"] == raw and latest["rul_pred"] == expected  # raw is kept, pred is clipped


def test_health_status_boundaries() -> None:
    values = (0, 30, 30.01, 60, 60.01, 125)
    assert [predict.health_status(v, TH) for v in values] == ["Critical", "Critical", "Warning", "Warning",
                                                              "Healthy", "Healthy"]
    assert predict.health_status(np.float64(10.0), TH) == "Critical"  # numpy numbers are fine


@pytest.mark.parametrize("bad_rul", [float("nan"), float("inf"), "x", True, None])
def test_health_status_rejects_non_finite_or_non_numeric_rul(bad_rul) -> None:
    with pytest.raises(ValueError, match="finite number"):
        predict.health_status(bad_rul, TH)


def test_health_status_rejects_bad_thresholds() -> None:
    with pytest.raises(ValueError, match="critical < warning"):
        predict.health_status(5, {"critical": 60, "warning": 30})
    with pytest.raises(ValueError, match="critical"):
        predict.health_status(5, {"critical": 1})
    with pytest.raises(ValueError, match="critical"):
        predict.health_status(5, None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- deep model through the same path
def test_deep_model_artifacts_use_the_sequence_path(small_cfg: dict, raw_files: dict) -> None:
    pytest.importorskip("torch")
    small_cfg["deep"].update(enabled=True, type="cnn", epochs=2, patience=2, batch_size=64)
    train.train_final("FD001", "deep_cnn", small_cfg, n_epochs=2)
    deep = predict.load_artifact("FD001", "deep_cnn")
    assert deep["flat"] is False
    table = predict.predict_engine(deep, _engine(1))
    latest = predict.predict_latest(deep, _engine(1, 12), TH)
    assert latest["rul_raw"] == pytest.approx(table["rul_raw"].iloc[11], abs=1e-4)


# ---------------------------------------------------------------- main()
def test_main_reports_no_models_then_runs_the_demo(small_cfg: dict, raw_files: dict, monkeypatch,
                                                   caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(config, "load_config", lambda path=None: small_cfg)
    caplog.set_level(logging.INFO)
    with pytest.raises(SystemExit, match="No trained models"):  # nothing trained yet: refuse, do not just warn
        predict.main()
    train.train_model("FD001", "ridge", small_cfg)
    predict.main()
    assert "Demo on FD001" in caplog.text and "NOT an accuracy check" in caplog.text
