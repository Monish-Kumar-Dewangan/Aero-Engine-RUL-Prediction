"""Tests for src/selection.py: the predeclared ranking and default-model rule (rule R10)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src import selection as sel


# ---------------------------------------------------------------- helpers
def _write_summary(model: str, val_cut: float, cv_std: float | None = None, *, subset: str = "FD001",
                   val_window: float = 20.0, cv_mean: float = 15.0) -> None:
    """Write reports/metrics/cv_summary_{subset}_{model}.json into the (redirected) metrics folder."""
    summary = {"val_cut_rmse": val_cut, "val_window_rmse": val_window,
               "cv_cut_rmse_mean": None if cv_std is None else cv_mean, "cv_cut_rmse_std": cv_std}
    (config.METRICS_DIR / f"cv_summary_{subset}_{model}.json").write_text(json.dumps(summary), encoding="utf-8")


def _row(model: str, val_cut: float, cv_std: float | None = 1.0) -> dict:
    return {"model": model, "val_cut_rmse": val_cut, "val_window_rmse": 20.0, "cv_cut_rmse_mean": 15.0,
            "cv_cut_rmse_std": np.nan if cv_std is None else cv_std}


def _table(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=sel.TABLE_COLUMNS)


@pytest.fixture()
def cfg(small_cfg: dict) -> dict:
    return small_cfg


# ---------------------------------------------------------------- (a) a clear winner
def test_a_model_better_by_more_than_the_tolerance_is_chosen(cfg: dict) -> None:
    table = _table(_row("ridge", 20.0, 0.5), _row("random_forest", 15.0, 0.5), _row("xgboost", 10.0, 0.5))
    name, reason = sel.choose_default_model(table, cfg)
    assert name == "xgboost"  # even though it is the most complex: nothing else is within 0.5 of it
    assert "outright lowest" in reason and "10.00" in reason and "0.50" in reason


# ---------------------------------------------------------------- (b) simplest within tolerance
def test_b_a_simpler_model_within_tolerance_beats_a_lower_rmse_complex_one(cfg: dict) -> None:
    table = _table(_row("ridge", 10.8, 1.0), _row("random_forest", 10.4, 1.0), _row("xgboost", 10.0, 1.0))
    name, reason = sel.choose_default_model(table, cfg)
    assert name == "ridge"  # tolerance 1.0, so all three are candidates; ridge is simplest
    assert "chosen over xgboost" in reason and "simpler" in reason and "within the tolerance of 1.00" in reason
    assert "does not separate" in reason


def test_b_the_lowest_model_is_kept_when_it_is_also_the_simplest(cfg: dict) -> None:
    table = _table(_row("ridge", 10.0, 1.0), _row("random_forest", 10.5, 1.0), _row("xgboost", 11.0, 1.0))
    name, reason = sel.choose_default_model(table, cfg)
    assert name == "ridge"
    assert "lowest" in reason and "also the simplest of the 3" in reason and "does not separate" in reason


def test_a_model_exactly_at_best_plus_tolerance_is_a_candidate(cfg: dict) -> None:
    table = _table(_row("ridge", 11.0, 1.0), _row("xgboost", 10.0, 1.0))  # 11.0 == 10.0 + 1.0
    assert sel.choose_default_model(table, cfg)[0] == "ridge"
    just_outside = _table(_row("ridge", 11.01, 1.0), _row("xgboost", 10.0, 1.0))
    assert sel.choose_default_model(just_outside, cfg)[0] == "xgboost"


def test_simplicity_follows_the_predeclared_order_in_the_config(cfg: dict) -> None:
    table = _table(_row("ridge", 10.0, 1.0), _row("random_forest", 10.1, 1.0), _row("xgboost", 10.2, 1.0))
    assert sel.choose_default_model(table, cfg)[0] == "ridge"
    cfg["selection"]["complexity_order"] = ["xgboost", "random_forest", "ridge", "deep_cnn", "deep_lstm"]
    assert sel.choose_default_model(table, cfg)[0] == "xgboost"


def test_exact_rmse_tie_goes_to_the_simpler_model(cfg: dict) -> None:
    table = _table(_row("xgboost", 10.0, 0.0), _row("ridge", 10.0, 0.0))
    assert sel.choose_default_model(table, cfg)[0] == "ridge"
    assert sel.rank_table(table, cfg)["model"].tolist() == ["ridge", "xgboost"]


# ---------------------------------------------------------------- (c) the tolerance
def test_c_tolerance_is_the_mean_fold_std_of_the_models_that_have_one(cfg: dict) -> None:
    table = _table(_row("ridge", 12.0, 1.0), _row("random_forest", 11.0, 2.0), _row("xgboost", 10.0, 3.0))
    ranking = sel.rank_table(table, cfg)
    assert (ranking["tolerance"] == 2.0).all()  # (1 + 2 + 3) / 3


def test_c_tolerance_does_not_depend_on_which_model_is_best(cfg: dict) -> None:
    stds = {"ridge": 1.0, "random_forest": 2.0, "xgboost": 6.0}
    one = _table(*[_row(m, v, stds[m]) for m, v in (("ridge", 10.0), ("random_forest", 30.0), ("xgboost", 40.0))])
    other = _table(*[_row(m, v, stds[m]) for m, v in (("ridge", 40.0), ("random_forest", 30.0), ("xgboost", 10.0))])
    assert sel.rank_table(one, cfg)["tolerance"].iloc[0] == sel.rank_table(other, cfg)["tolerance"].iloc[0] == 3.0


def test_c_a_wide_fold_std_widens_the_set_of_candidates(cfg: dict) -> None:
    tight = _table(_row("ridge", 14.0, 0.5), _row("xgboost", 10.0, 0.5))
    wide = _table(_row("ridge", 14.0, 5.0), _row("xgboost", 10.0, 5.0))
    assert sel.choose_default_model(tight, cfg)[0] == "xgboost"
    assert sel.choose_default_model(wide, cfg)[0] == "ridge"


# ---------------------------------------------------------------- (d) reference models
def test_d_reference_models_are_never_ranked_or_chosen_even_if_passed_in(cfg: dict) -> None:
    table = _table(_row("dummy_mean", 1.0, 0.0), _row("ridge", 10.0, 1.0), _row("xgboost", 9.0, 1.0))
    assert sel.choose_default_model(table, cfg)[0] != "dummy_mean"
    assert "dummy_mean" not in sel.rank_table(table, cfg)["model"].tolist()
    assert sel.rank_table(table, cfg)["tolerance"].iloc[0] == 1.0  # dummy_mean's std of 0.0 is not averaged in


def test_d_summary_files_of_reference_models_are_not_loaded(cfg: dict) -> None:
    _write_summary("ridge", 10.0, 1.0)
    _write_summary("dummy_mean", 1.0, 0.0)
    assert sel.load_selection_table("FD001", cfg)["model"].tolist() == ["ridge"]
    cfg["models"] = cfg["models"] + ["dummy_mean"]  # even if someone lists it among the models
    cfg["selection"]["complexity_order"].append("dummy_mean")
    assert "dummy_mean" not in sel.load_selection_table("FD001", cfg)["model"].tolist()


# ---------------------------------------------------------------- (e) deep model without CV
def test_e_missing_cv_stds_give_a_tolerance_of_zero_without_crashing(cfg: dict) -> None:
    cfg["deep"].update(enabled=True, type="cnn")
    table = _table(_row("deep_cnn", 9.0, None))
    ranking = sel.rank_table(table, cfg)
    assert ranking["tolerance"].iloc[0] == 0.0
    assert sel.choose_default_model(table, cfg)[0] == "deep_cnn"


def test_e_deep_model_does_not_drag_the_tolerance_down(cfg: dict) -> None:
    cfg["deep"].update(enabled=True, type="lstm")
    table = _table(_row("ridge", 10.0, 2.0), _row("random_forest", 12.0, 4.0), _row("deep_lstm", 9.5, None))
    assert sel.rank_table(table, cfg)["tolerance"].iloc[0] == 3.0  # mean of 2.0 and 4.0; the NaN is ignored


# ---------------------------------------------------------------- (f) all entry points agree
def test_f_rank_models_default_model_name_and_choose_default_model_agree(cfg: dict) -> None:
    _write_summary("ridge", 12.5, 1.0)
    _write_summary("random_forest", 12.0, 1.5)
    _write_summary("xgboost", 11.8, 2.0)
    ranking = sel.rank_models("FD001", cfg)
    from_table = sel.choose_default_model(sel.load_selection_table("FD001", cfg), cfg)
    name = sel.default_model_name("FD001", cfg)
    assert name == from_table[0] == ranking.loc[ranking["is_default"], "model"].iloc[0]
    assert sel.default_model_reason("FD001", cfg) == from_table[1]
    assert ranking["is_default"].sum() == 1


def test_f_predict_best_model_name_agrees_with_selection(cfg: dict) -> None:
    """Skipped until src/predict.py exists; then it checks the app's model choice uses the same rule."""
    predict = pytest.importorskip("src.predict")
    _write_summary("ridge", 12.5, 1.0)
    _write_summary("random_forest", 12.0, 1.5)
    _write_summary("xgboost", 11.8, 2.0)
    assert predict.best_model_name("FD001") == sel.default_model_name("FD001", config.load_config())


# ---------------------------------------------------------------- (g) never touches evaluation data
def test_g_selection_source_never_references_evaluation_files() -> None:
    source = Path(sel.__file__).read_text(encoding="utf-8")
    for forbidden in ("load_test", "load_test_rul", "test_predictions", "metrics_{", "RUL_"):
        assert forbidden not in source


def test_g_selection_ignores_evaluation_files_and_never_reads_csv(cfg: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_summary("ridge", 12.0, 1.0)
    _write_summary("xgboost", 10.0, 1.0)
    before = (sel.default_model_name("FD001", cfg), sel.rank_models("FD001", cfg).to_dict("records"))
    # Evaluation-style files that would flip the result if they were read.
    (config.METRICS_DIR / "test_predictions_FD001_ridge.csv").write_text("unit_id,rul_pred\n1,0\n", encoding="utf-8")
    (config.METRICS_DIR / "metrics_FD001_ridge.csv").write_text("model,rmse\nridge,0.0\n", encoding="utf-8")

    def _fail(*args, **kwargs):
        raise AssertionError("selection must not read CSV files")

    monkeypatch.setattr(pd, "read_csv", _fail)
    after = (sel.default_model_name("FD001", cfg), sel.rank_models("FD001", cfg).to_dict("records"))
    assert before == after


# ---------------------------------------------------------------- load_selection_table
def test_load_selection_table_columns_order_and_nan_for_missing_cv(cfg: dict) -> None:
    cfg["deep"].update(enabled=True, type="cnn")
    _write_summary("xgboost", 10.0, 1.0, val_window=18.0, cv_mean=14.0)
    _write_summary("ridge", 12.0, 2.0)
    _write_summary("deep_cnn", 9.0, None)
    table = sel.load_selection_table("FD001", cfg)
    assert list(table.columns) == sel.TABLE_COLUMNS
    assert table["model"].tolist() == ["ridge", "xgboost", "deep_cnn"]  # config order, deep model last
    xgb = table[table["model"] == "xgboost"].iloc[0]
    assert (xgb["val_cut_rmse"], xgb["val_window_rmse"], xgb["cv_cut_rmse_mean"], xgb["cv_cut_rmse_std"]) == (10.0, 18.0, 14.0, 1.0)
    deep = table[table["model"] == "deep_cnn"].iloc[0]
    assert np.isnan(deep["cv_cut_rmse_mean"]) and np.isnan(deep["cv_cut_rmse_std"])


def test_load_selection_table_skips_models_without_a_summary_and_warns(cfg: dict, caplog: pytest.LogCaptureFixture) -> None:
    _write_summary("ridge", 12.0, 1.0)
    with caplog.at_level(logging.WARNING, logger="src.selection"):
        table = sel.load_selection_table("FD001", cfg)
    assert table["model"].tolist() == ["ridge"]
    assert any("random_forest" in record.getMessage() for record in caplog.records)


def test_load_selection_table_skips_a_summary_without_val_cut_rmse(cfg: dict) -> None:
    (config.METRICS_DIR / "cv_summary_FD001_ridge.json").write_text(json.dumps({"val_window_rmse": 1.0}), encoding="utf-8")
    _write_summary("xgboost", 10.0, 1.0)
    assert sel.load_selection_table("FD001", cfg)["model"].tolist() == ["xgboost"]


def test_load_selection_table_ignores_other_subsets_and_disabled_models(cfg: dict) -> None:
    _write_summary("ridge", 9.0, 1.0, subset="FD002")
    _write_summary("ridge", 12.0, 1.0)
    _write_summary("deep_cnn", 5.0, None)  # the deep model is disabled in the config
    table = sel.load_selection_table("FD001", cfg)
    assert table["model"].tolist() == ["ridge"] and table["val_cut_rmse"].tolist() == [12.0]


def test_load_selection_table_rejects_invalid_json(cfg: dict) -> None:
    (config.METRICS_DIR / "cv_summary_FD001_ridge.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        sel.load_selection_table("FD001", cfg)


# ---------------------------------------------------------------- rank_table / empty cases
def test_rank_table_columns_sorting_flags_and_no_mutation(cfg: dict) -> None:
    table = _table(_row("ridge", 14.0, 1.0), _row("random_forest", 12.9, 1.4), _row("xgboost", 12.4, 1.9))
    snapshot = table.copy()
    ranking = sel.rank_table(table, cfg)
    assert list(ranking.columns) == sel.RANK_COLUMNS
    assert ranking["model"].tolist() == ["xgboost", "random_forest", "ridge"]  # sorted by val_cut_rmse
    assert ranking["within_tolerance_of_best"].tolist() == [True, True, False]  # tolerance 1.4: 12.4 + 1.4 = 13.8
    assert ranking["is_default"].tolist() == [False, True, False]  # no winner declared: the simplicity rule picked it
    assert table.equals(snapshot)


def test_nothing_trained_gives_none_a_helpful_reason_and_an_empty_ranking(cfg: dict) -> None:
    assert sel.default_model_name("FD001", cfg) is None
    assert "python -m src.train" in sel.default_model_reason("FD001", cfg)
    ranking = sel.rank_models("FD001", cfg)
    assert ranking.empty and list(ranking.columns) == sel.RANK_COLUMNS
    with pytest.raises(ValueError, match="python -m src.train"):
        sel.choose_default_model(sel.load_selection_table("FD001", cfg), cfg)


def test_a_model_missing_from_complexity_order_raises(cfg: dict) -> None:
    with pytest.raises(ValueError, match="complexity_order"):
        sel.choose_default_model(_table(_row("mystery_model", 10.0, 1.0)), cfg)
