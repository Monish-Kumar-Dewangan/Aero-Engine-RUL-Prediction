"""Tests for src/models.py (tiny synthetic regression data; no C-MAPSS files needed)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src import metrics
from src import models as md


def _regression_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A learnable problem: 400 training rows, 200 validation rows, 6 features, a little noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(600, 6))
    y = 3.0 * x[:, 0] - 2.0 * x[:, 1] + np.sin(x[:, 2]) + rng.normal(0.0, 0.3, size=600)
    return x[:400], y[:400], x[400:], y[400:]


@pytest.fixture()
def cfg(small_cfg: dict) -> dict:
    """small_cfg with room for XGBoost to stop early well before n_estimators."""
    small_cfg["xgboost"].update(n_estimators=300, learning_rate=0.3, early_stopping_rounds=10)
    return small_cfg


# ---------------------------------------------------------------- n_trees_from_best_iteration
@pytest.mark.parametrize("best_iteration", [0, 1, 9, 99])
def test_n_trees_from_best_iteration_adds_one(best_iteration: int) -> None:
    assert md.n_trees_from_best_iteration(best_iteration) == best_iteration + 1
    assert md.n_trees_from_best_iteration(0) == 1  # the first tree is iteration 0


def test_n_trees_from_best_iteration_rejects_negative() -> None:
    with pytest.raises(ValueError, match="best_iteration"):
        md.n_trees_from_best_iteration(-1)


# ---------------------------------------------------------------- get_model
def test_model_names_constant() -> None:
    assert md.MODEL_NAMES == ["ridge", "random_forest", "xgboost", "dummy_mean"]


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [("ridge", Pipeline), ("random_forest", RandomForestRegressor),
     ("xgboost", XGBRegressor), ("dummy_mean", DummyRegressor)],
)
def test_get_model_builds_the_right_type(cfg: dict, name: str, expected_type: type) -> None:
    assert isinstance(md.get_model(name, cfg), expected_type)


def test_ridge_is_a_scaler_plus_ridge_pipeline_fitted_inside_each_fit(cfg: dict) -> None:
    model = md.get_model("ridge", cfg)
    assert [step for step, _ in model.steps] == ["scaler", "ridge"]
    assert model.named_steps["ridge"].alpha == cfg["ridge"]["alpha"]
    x_train, y_train, _, _ = _regression_data()
    x_shifted = x_train * 50.0 + 1000.0  # wildly different scale: the scaler must learn it from THIS fit
    model.fit(x_shifted, y_train)
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, x_shifted.mean(axis=0))


def test_get_model_returns_a_fresh_object_every_call(cfg: dict) -> None:
    for name in md.MODEL_NAMES:
        assert md.get_model(name, cfg) is not md.get_model(name, cfg)


def test_models_take_their_settings_and_seed_from_the_config(cfg: dict) -> None:
    forest = md.get_model("random_forest", cfg)
    assert forest.random_state == cfg["seed"]
    assert forest.n_estimators == cfg["random_forest"]["n_estimators"]
    assert forest.max_depth == cfg["random_forest"]["max_depth"]
    booster = md.get_model("xgboost", cfg)
    assert booster.random_state == cfg["seed"]
    assert booster.learning_rate == cfg["xgboost"]["learning_rate"]
    assert booster.max_depth == cfg["xgboost"]["max_depth"]
    assert booster.n_estimators == 300


def test_xgboost_early_stopping_rounds_is_set_only_when_requested(cfg: dict) -> None:
    assert md.get_model("xgboost", cfg).get_params()["early_stopping_rounds"] is None
    assert md.get_model("xgboost", cfg, early_stopping=False).get_params()["early_stopping_rounds"] is None
    stopping = md.get_model("xgboost", cfg, early_stopping=True)
    assert stopping.get_params()["early_stopping_rounds"] == cfg["xgboost"]["early_stopping_rounds"]


def test_n_estimators_override_applies_to_xgboost_only(cfg: dict) -> None:
    assert md.get_model("xgboost", cfg, n_estimators=37).n_estimators == 37
    forest = md.get_model("random_forest", cfg, n_estimators=37)
    assert forest.n_estimators == cfg["random_forest"]["n_estimators"]  # ignored on purpose


def test_n_estimators_must_be_positive(cfg: dict) -> None:
    with pytest.raises(ValueError, match="n_estimators"):
        md.get_model("xgboost", cfg, n_estimators=0)


@pytest.mark.parametrize("bad_name", ["deep_cnn", "lasso", ""])
def test_unknown_model_name_raises_and_points_to_deep_models(cfg: dict, bad_name: str) -> None:
    with pytest.raises(ValueError, match="deep_models.py"):
        md.get_model(bad_name, cfg)


# ---------------------------------------------------------------- fit_model
def test_fit_model_returns_the_tree_count_for_xgboost_with_early_stopping(cfg: dict) -> None:
    x_train, y_train, x_val, y_val = _regression_data()
    model = md.get_model("xgboost", cfg, early_stopping=True)
    trees = md.fit_model(model, x_train, y_train, x_val, y_val)
    assert trees == model.best_iteration + 1
    assert 1 <= trees < cfg["xgboost"]["n_estimators"]  # it really stopped early on this easy problem


@pytest.mark.parametrize("name", ["ridge", "random_forest", "dummy_mean"])
def test_fit_model_returns_none_for_non_xgboost_models(cfg: dict, name: str) -> None:
    x_train, y_train, x_val, y_val = _regression_data()
    model = md.get_model(name, cfg)
    assert md.fit_model(model, x_train, y_train, x_val, y_val) is None
    assert model.predict(x_val).shape == (len(x_val),)  # and it is fitted


def test_fit_model_returns_none_for_xgboost_without_early_stopping(cfg: dict) -> None:
    x_train, y_train, _, _ = _regression_data()
    model = md.get_model("xgboost", cfg, n_estimators=20)
    assert md.fit_model(model, x_train, y_train) is None


@pytest.mark.parametrize("missing", ["none", "empty"])
def test_early_stopping_without_validation_data_raises(cfg: dict, missing: str) -> None:
    x_train, y_train, x_val, y_val = _regression_data()
    model = md.get_model("xgboost", cfg, early_stopping=True)
    args = (None, None) if missing == "none" else (x_val[:0], y_val[:0])
    with pytest.raises(ValueError, match="X_val"):
        md.fit_model(model, x_train, y_train, *args)


def test_early_stopping_really_uses_the_validation_set_it_is_given(cfg: dict) -> None:
    """Informative validation labels keep improving; random ones stop sooner. Proves eval_set is wired in."""
    x_train, y_train, x_val, y_val = _regression_data()
    shuffled = np.random.default_rng(5).permutation(y_val)
    good = md.fit_model(md.get_model("xgboost", cfg, early_stopping=True), x_train, y_train, x_val, y_val)
    noise = md.fit_model(md.get_model("xgboost", cfg, early_stopping=True), x_train, y_train, x_val, shuffled)
    assert noise < good


# ---------------------------------------------------------------- XGBoost best_iteration semantics
def test_xgboost_predict_after_early_stopping_uses_exactly_best_iteration_plus_one_trees(cfg: dict) -> None:
    """Guards the +1 conversion on the INSTALLED XGBoost version (see the note in models.py)."""
    x_train, y_train, x_val, y_val = _regression_data()
    model = md.get_model("xgboost", cfg, early_stopping=True)
    trees = md.fit_model(model, x_train, y_train, x_val, y_val)
    default = model.predict(x_val)
    np.testing.assert_allclose(default, model.predict(x_val, iteration_range=(0, trees)))
    assert not np.allclose(default, model.predict(x_val, iteration_range=(0, trees - 1)))  # off by one differs
    rounds_trained = model.get_booster().num_boosted_rounds()
    assert rounds_trained == trees + cfg["xgboost"]["early_stopping_rounds"]  # stopped N rounds after the best


def test_refitting_with_the_tree_count_reproduces_the_early_stopped_model(cfg: dict) -> None:
    """This is how CV and the final model reuse best_n_estimators without any early stopping."""
    x_train, y_train, x_val, y_val = _regression_data()
    stopped = md.get_model("xgboost", cfg, early_stopping=True)
    trees = md.fit_model(stopped, x_train, y_train, x_val, y_val)
    refit = md.get_model("xgboost", cfg, n_estimators=trees)
    assert md.fit_model(refit, x_train, y_train) is None
    np.testing.assert_allclose(refit.predict(x_val), stopped.predict(x_val), atol=1e-5)


# ---------------------------------------------------------------- behaviour of the models
def test_dummy_mean_predicts_the_training_mean(cfg: dict) -> None:
    x_train, y_train, x_val, _ = _regression_data()
    model = md.get_model("dummy_mean", cfg)
    md.fit_model(model, x_train, y_train)
    np.testing.assert_allclose(model.predict(x_val), np.full(len(x_val), y_train.mean()))


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_same_seed_gives_identical_predictions(cfg: dict, name: str) -> None:
    x_train, y_train, x_val, _ = _regression_data()
    first = md.get_model(name, cfg, n_estimators=20 if name == "xgboost" else None)
    second = md.get_model(name, cfg, n_estimators=20 if name == "xgboost" else None)
    md.fit_model(first, x_train, y_train)
    md.fit_model(second, x_train, y_train)
    np.testing.assert_array_equal(first.predict(x_val), second.predict(x_val))


@pytest.mark.parametrize("name", ["ridge", "random_forest", "xgboost"])
def test_every_real_model_beats_the_dummy_on_learnable_data(cfg: dict, name: str) -> None:
    x_train, y_train, x_val, y_val = _regression_data()
    dummy = md.get_model("dummy_mean", cfg)
    md.fit_model(dummy, x_train, y_train)
    model = md.get_model(name, cfg, n_estimators=60 if name == "xgboost" else None)
    md.fit_model(model, x_train, y_train)
    assert metrics.rmse(y_val, model.predict(x_val)) < 0.6 * metrics.rmse(y_val, dummy.predict(x_val))
