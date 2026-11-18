"""Tests for src/evaluate.py (synthetic engines with KNOWN truth; models are trained with the real train.py code).

conftest.py writes test engines whose true RUL is known exactly (raw_files["test_rul"]); engine 1 has only
5 cycles (shorter than the window) and a true RUL above the cap, engine 2 stops one cycle before failure.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

from src import config, data_loader, evaluate, features, metrics, predict, selection, train

CAP = 30  # rul_cap in the test configuration (small_cfg)


# ---------------------------------------------------------------- helpers
@pytest.fixture()
def cfg(small_cfg: dict, raw_files: dict) -> dict:
    """The small test configuration, with the synthetic raw files already written."""
    return small_cfg


@pytest.fixture()
def trained(cfg: dict) -> dict:
    """ridge, xgboost and dummy_mean fully trained (selection, CV and final), as `python -m src.train` would."""
    for name in ("ridge", "xgboost", "dummy_mean"):
        train.train_model("FD001", name, cfg)
    return cfg


def _metric_files() -> set[str]:
    return {path.name for path in config.METRICS_DIR.iterdir()}


# ---------------------------------------------------------------- evaluate_model: files and numbers
def test_evaluate_model_writes_exactly_its_own_two_files(cfg: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    before = _metric_files()
    evaluate.evaluate_model("FD001", "ridge", cfg)
    assert _metric_files() - before == {"test_predictions_FD001_ridge.csv", "metrics_FD001_ridge.csv"}


def test_test_predictions_hold_the_known_truth_capped_truth_and_clipped_predictions(cfg: dict, raw_files: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    evaluate.evaluate_model("FD001", "ridge", cfg)
    preds = pd.read_csv(config.METRICS_DIR / "test_predictions_FD001_ridge.csv")
    assert list(preds.columns) == evaluate.TEST_PREDICTION_COLUMNS
    assert preds["unit_id"].tolist() == list(range(1, raw_files["n_test"] + 1))
    np.testing.assert_array_equal(preds["rul_true_uncapped"], raw_files["test_rul"])
    np.testing.assert_array_equal(preds["rul_true_capped"], np.minimum(raw_files["test_rul"], CAP))
    np.testing.assert_array_equal(preds["rul_pred"], np.clip(preds["rul_pred_raw"], 0, CAP))


def test_metric_rows_are_protocol_a_and_b_computed_from_the_saved_predictions(cfg: dict, raw_files: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    table = evaluate.evaluate_model("FD001", "ridge", cfg)
    preds = pd.read_csv(config.METRICS_DIR / "test_predictions_FD001_ridge.csv")
    assert list(table.columns) == evaluate.TABLE_COLUMNS
    assert table[["eval_unit", "protocol"]].values.tolist() == [["test_last_window", "A"], ["test_last_window", "B"]]
    expected_a = metrics.evaluate_all(preds["rul_true_capped"], preds["rul_pred"])
    expected_b = metrics.evaluate_all(preds["rul_true_uncapped"], preds["rul_pred"])
    for key in ("mae", "rmse", "nasa_score_sum", "nasa_score_mean"):
        assert table.loc[0, key] == pytest.approx(expected_a[key])
        assert table.loc[1, key] == pytest.approx(expected_b[key])
    assert table["n_samples"].tolist() == [raw_files["n_test"]] * 2
    pd.testing.assert_frame_equal(pd.read_csv(config.METRICS_DIR / "metrics_FD001_ridge.csv"), table)


def test_n_true_rul_above_cap_counts_engines_strictly_above_the_cap(cfg: dict, raw_files: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    expected = int((raw_files["test_rul"] > CAP).sum())
    assert expected >= 1  # engine 1 is cut after 5 cycles, so its true RUL is above the cap
    assert evaluate.evaluate_model("FD001", "ridge", cfg)["n_true_rul_above_cap"].tolist() == [expected, expected]


def test_an_engine_exactly_at_the_cap_is_not_counted_as_above_it(cfg: dict) -> None:
    """True RUL 30 (= cap) is representable, so it is NOT above the cap; 31 is."""
    train.train_final("FD001", "ridge", cfg)
    (config.RAW_DIR / "RUL_FD001.txt").write_text("".join(f"{v}\n" for v in (30, 31, 29, 100, 5, 30)))
    table = evaluate.evaluate_model("FD001", "ridge", cfg)
    assert table["n_true_rul_above_cap"].tolist() == [2, 2]
    preds = pd.read_csv(config.METRICS_DIR / "test_predictions_FD001_ridge.csv")
    assert preds["rul_true_capped"].tolist() == [30, 30, 29, 30, 5, 30]
    assert preds["rul_true_uncapped"].tolist() == [30, 31, 29, 100, 5, 30]


# ---------------------------------------------------------------- the last-window rule (R6)
def test_predictions_are_the_last_window_of_each_engine_even_when_shorter_than_the_window(cfg: dict) -> None:
    train.train_final("FD001", "xgboost", cfg, n_estimators=15)
    evaluate.evaluate_model("FD001", "xgboost", cfg)
    preds = pd.read_csv(config.METRICS_DIR / "test_predictions_FD001_xgboost.csv")
    artifact = predict.load_artifact("FD001", "xgboost")
    test_df = data_loader.load_test("FD001")
    assert len(test_df[test_df["unit_id"] == 1]) == 5 < artifact["window_size"]  # engine 1 needs padding

    # The training-time path, written out without going through predict.py.
    transformed = artifact["preprocessor"].transform(test_df)
    x, _, meta, _ = features.build_dataset(transformed, artifact["feature_cols"], artifact["window_size"],
                                           flat=True, last_only=True)
    assert meta["unit_id"].tolist() == list(range(1, 7))
    np.testing.assert_allclose(preds["rul_pred_raw"], artifact["model"].predict(x), rtol=1e-6)


# ---------------------------------------------------------------- evaluate_model: errors
def test_missing_artifact_points_to_the_training_command(cfg: dict) -> None:
    with pytest.raises(FileNotFoundError, match=r"python -m src\.train"):
        evaluate.evaluate_model("FD001", "ridge", cfg)


def test_a_cap_that_differs_from_the_trained_cap_is_refused(cfg: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    with pytest.raises(ValueError, match="rul_cap=30 but config.yaml now says 99"):
        evaluate.evaluate_model("FD001", "ridge", dict(cfg, rul_cap=99))


def test_missing_rul_file_names_the_file(cfg: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    (config.RAW_DIR / "RUL_FD001.txt").unlink()
    with pytest.raises(FileNotFoundError, match="RUL_FD001"):
        evaluate.evaluate_model("FD001", "ridge", cfg)


def test_a_rul_file_with_the_wrong_number_of_rows_is_refused(cfg: dict) -> None:
    train.train_final("FD001", "ridge", cfg)
    (config.RAW_DIR / "RUL_FD001.txt").write_text("10\n20\n")
    with pytest.raises(ValueError, match="6 engines but the RUL file has 2"):
        evaluate.evaluate_model("FD001", "ridge", cfg)


# ---------------------------------------------------------------- check_evaluation_complete
def test_evaluation_is_complete_only_when_every_enabled_model_has_test_predictions(trained: dict) -> None:
    trained["models"] = ["ridge", "xgboost"]
    assert evaluate.check_evaluation_complete("FD001", trained) is False
    evaluate.evaluate_model("FD001", "ridge", trained)
    assert evaluate.check_evaluation_complete("FD001", trained) is False
    evaluate.evaluate_model("FD001", "xgboost", trained)
    assert evaluate.check_evaluation_complete("FD001", trained) is True  # the dummy reference is not required


# ---------------------------------------------------------------- build_comparison_table
def test_comparison_table_has_one_row_per_model_and_evaluation_unit(trained: dict, caplog: pytest.LogCaptureFixture) -> None:
    for name in ("ridge", "xgboost", "dummy_mean"):
        evaluate.evaluate_model("FD001", name, trained)
    caplog.set_level(logging.WARNING)
    table = evaluate.build_comparison_table("FD001", trained)
    assert "Required model random_forest" in caplog.text  # the missing required model is reported, not hidden
    assert list(table.columns) == evaluate.TABLE_COLUMNS
    assert table["model"].unique().tolist() == ["ridge", "xgboost", "dummy_mean"]  # simplest first, reference last
    assert len(table) == 3 * 6 and not table.duplicated(["model", "eval_unit", "protocol"]).any()
    for name in ("ridge", "xgboost", "dummy_mean"):
        rows = table[table["model"] == name]
        assert rows["eval_unit"].tolist() == ["test_last_window"] * 2 + ["val_cut", "val_window", "cv_oof_cut", "cv_oof_window"]
        assert rows["protocol"].tolist() == ["A", "B", "n/a", "n/a", "n/a", "n/a"]


def test_validation_and_oof_rows_agree_with_what_train_saved(trained: dict) -> None:
    evaluate.evaluate_model("FD001", "ridge", trained)
    table = evaluate.build_comparison_table("FD001", trained)
    rows = table[table["model"] == "ridge"].set_index("eval_unit")
    summary = json.loads((config.METRICS_DIR / "cv_summary_FD001_ridge.json").read_text())
    assert rows.loc["val_cut", "rmse"] == pytest.approx(summary["val_cut_rmse"])
    assert rows.loc["val_window", "rmse"] == pytest.approx(summary["val_window_rmse"])
    oof_cut = pd.read_csv(config.METRICS_DIR / "oof_cut_FD001_ridge.csv")
    assert rows.loc["cv_oof_cut", "n_samples"] == len(oof_cut)
    assert rows.loc["cv_oof_cut", "n_true_rul_above_cap"] == int((oof_cut["y_true_uncapped"] > oof_cut["y_true"]).sum())


def test_comparison_table_is_written_idempotent_and_rebuilt_from_scratch(trained: dict) -> None:
    for name in ("ridge", "xgboost", "dummy_mean"):
        evaluate.evaluate_model("FD001", name, trained)
    first = evaluate.build_comparison_table("FD001", trained)
    pd.testing.assert_frame_equal(evaluate.read_comparison_table("FD001"), first)
    pd.testing.assert_frame_equal(evaluate.build_comparison_table("FD001", trained), first)  # same result twice
    for path in config.METRICS_DIR.glob("*FD001_xgboost*"):  # a model's files disappear ...
        path.unlink()
    rebuilt = evaluate.build_comparison_table("FD001", trained)
    assert "xgboost" not in rebuilt["model"].unique() and len(rebuilt) == 12  # ... and so do its rows


def test_a_subset_without_results_gives_an_empty_table_and_no_file(trained: dict) -> None:
    assert evaluate.build_comparison_table("FD002", trained).empty
    assert not (config.METRICS_DIR / "model_comparison_FD002.csv").exists()


def test_a_prediction_file_missing_a_column_is_reported_by_name(trained: dict) -> None:
    path = config.METRICS_DIR / "val_cut_FD001_ridge.csv"
    pd.read_csv(path).drop(columns=["y_true_uncapped"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="val_cut_FD001_ridge.csv is missing column"):
        evaluate.build_comparison_table("FD001", trained)


def test_read_comparison_table_keeps_the_na_protocol_label(trained: dict) -> None:
    evaluate.evaluate_model("FD001", "ridge", trained)
    evaluate.build_comparison_table("FD001", trained)
    path = config.METRICS_DIR / "model_comparison_FD001.csv"
    n_na = int((evaluate.build_comparison_table("FD001", trained)["protocol"] == "n/a").sum())
    assert n_na == 3 * 4  # three models, four validation or OOF rows each
    assert pd.read_csv(path)["protocol"].isna().sum() == n_na  # the trap: a bare read_csv turns 'n/a' into NaN
    assert evaluate.read_comparison_table("FD001")["protocol"].tolist().count("n/a") == n_na
    with pytest.raises(FileNotFoundError, match=r"python -m src\.evaluate"):
        evaluate.read_comparison_table("FD003")


# ---------------------------------------------------------------- test results never influence model choice
def test_evaluating_on_the_test_set_does_not_change_the_default_model_or_ranking(trained: dict) -> None:
    def snapshot():
        return selection.default_model_name("FD001", trained), selection.rank_models("FD001", trained).to_dict("records")

    before = snapshot()
    for name in ("ridge", "xgboost", "dummy_mean"):
        evaluate.evaluate_model("FD001", name, trained)
    evaluate.build_comparison_table("FD001", trained)
    assert snapshot() == before


# ---------------------------------------------------------------- main()
def test_main_evaluates_every_trained_model_and_prints_the_reminders(trained: dict, monkeypatch,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    trained["models"] = ["ridge", "xgboost"]
    monkeypatch.setattr(config, "load_config", lambda path=None: trained)
    caplog.set_level(logging.INFO)
    evaluate.main()
    for name in ("ridge", "xgboost", "dummy_mean"):  # the reference model is evaluated too
        assert (config.METRICS_DIR / f"test_predictions_FD001_{name}.csv").exists()
    assert (config.METRICS_DIR / "model_comparison_FD001.csv").exists()
    assert "NOT used to choose" in caplog.text and "Changes made after viewing test results" in caplog.text
    assert evaluate.check_evaluation_complete("FD001", trained)


def test_main_without_trained_models_exits_with_the_training_command(cfg: dict, monkeypatch) -> None:
    monkeypatch.setattr(config, "load_config", lambda path=None: cfg)
    with pytest.raises(SystemExit, match=r"python -m src\.train"):
        evaluate.main()


def test_main_without_test_files_exits_naming_the_missing_file(trained: dict, monkeypatch) -> None:
    (config.RAW_DIR / "test_FD001.txt").unlink()
    monkeypatch.setattr(config, "load_config", lambda path=None: trained)
    with pytest.raises(SystemExit, match="test_FD001"):
        evaluate.main()


def test_main_skips_models_that_were_never_trained_with_a_warning(cfg: dict, monkeypatch,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    train.train_model("FD001", "ridge", cfg)
    monkeypatch.setattr(config, "load_config", lambda path=None: cfg)
    caplog.set_level(logging.WARNING)
    evaluate.main()
    assert "No trained artifact for random_forest" in caplog.text
    assert (config.METRICS_DIR / "test_predictions_FD001_ridge.csv").exists()
    assert not (config.METRICS_DIR / "test_predictions_FD001_random_forest.csv").exists()
