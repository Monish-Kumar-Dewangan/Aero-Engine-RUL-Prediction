"""Unit tests for src/deep_models.py (PyTorch CNN and LSTM)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

pytest.importorskip(
    "torch",
    reason="PyTorch is optional and not installed (only needed for PyTorch deep-model tests and scripts/deep_models_study.py).",
)

from src import deep_models


def test_build_network_cnn_and_lstm() -> None:
    cnn = deep_models._build_network("cnn", n_features=14, window_size=30)
    assert cnn is not None
    lstm = deep_models._build_network("lstm", n_features=14, window_size=30)
    assert lstm is not None
    with pytest.raises(ValueError, match="Unknown deep model type"):
        deep_models._build_network("transformer", n_features=14, window_size=30)


def test_deep_regressor_fit_and_predict_cnn() -> None:
    cfg = {
        "deep": {"enabled": True, "type": "cnn", "epochs": 3, "batch_size": 16, "lr": 0.01, "patience": 2},
        "seed": 42,
    }
    reg = deep_models.DeepRegressor(cfg)
    assert reg.model_type == "cnn"

    with pytest.raises(NotFittedError):
        _ = reg.best_epochs

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(32, 10, 4))
    y_train = rng.uniform(10.0, 100.0, size=32)
    x_val = rng.normal(size=(16, 10, 4))
    y_val = rng.uniform(10.0, 100.0, size=16)

    reg.fit(x_train, y_train, x_val, y_val)
    assert reg.best_epochs >= 1
    assert len(reg.history_) > 0

    preds = reg.predict(x_val)
    assert preds.shape == (16,)
    assert np.isfinite(preds).all()


def test_deep_regressor_fit_and_predict_lstm() -> None:
    cfg = {
        "deep": {"enabled": True, "type": "lstm", "epochs": 2, "batch_size": 16, "lr": 0.01, "patience": 2},
        "seed": 42,
    }
    reg = deep_models.DeepRegressor(cfg)
    assert reg.model_type == "lstm"

    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(32, 10, 4))
    y_train = rng.uniform(10.0, 100.0, size=32)

    # Train without validation
    reg.fit(x_train, y_train, n_epochs=2)
    assert reg.best_epochs == 2

    preds = reg.predict(x_train[:5])
    assert preds.shape == (5,)
    assert np.isfinite(preds).all()


def test_deep_regressor_input_validation() -> None:
    cfg = {
        "deep": {"enabled": True, "type": "cnn", "epochs": 2, "batch_size": 16, "lr": 0.01, "patience": 2},
        "seed": 42,
    }
    reg = deep_models.DeepRegressor(cfg)
    with pytest.raises(ValueError, match="shape"):
        reg.fit(np.zeros((10, 5)), np.zeros(10))
    with pytest.raises(ValueError, match="finite"):
        reg.fit(np.zeros((10, 5, 2)), np.full(10, np.nan))
