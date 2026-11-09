"""Tests for src/config.py: the default config is valid and bad configs are rejected."""
from __future__ import annotations

import logging
import random

import numpy as np
import pytest
import yaml

from src import config


@pytest.fixture()
def cfg() -> dict:
    """A fresh dict loaded from the project's real config.yaml (new copy per test)."""
    return config.load_config()


# ---------------------------------------------------------------- default config
def test_default_config_passes(cfg: dict) -> None:
    config.validate_config(cfg)  # must not raise
    assert cfg["subset"] in config.VALID_SUBSETS
    for name in config.REQUIRED_MODELS:
        assert name in cfg["models"]


# ---------------------------------------------------------------- required models
@pytest.mark.parametrize("missing", config.REQUIRED_MODELS)
def test_removing_a_required_model_raises_and_names_it(cfg: dict, missing: str) -> None:
    cfg["models"].remove(missing)
    with pytest.raises(ValueError) as error:
        config.validate_config(cfg)
    message = str(error.value)
    assert missing in message
    # Only the missing model is named, not the ones that are still present.
    for other in config.REQUIRED_MODELS:
        if other != missing:
            assert other not in message


def test_removing_several_required_models_names_all(cfg: dict) -> None:
    cfg["models"] = ["ridge"]
    with pytest.raises(ValueError) as error:
        config.validate_config(cfg)
    assert "random_forest" in str(error.value)
    assert "xgboost" in str(error.value)


def test_allow_partial_models_passes_with_warning(cfg: dict, caplog: pytest.LogCaptureFixture) -> None:
    cfg["models"].remove("xgboost")
    cfg["allow_partial_models"] = True
    with caplog.at_level(logging.WARNING, logger="src.config"):
        config.validate_config(cfg)  # must not raise
    assert any("xgboost" in record.getMessage() for record in caplog.records)
    assert any(record.levelno == logging.WARNING for record in caplog.records)


# ---------------------------------------------------------------- invalid values
@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("window_size", 1),
        ("window_size", 0),
        ("window_size", True),  # a bool is not a valid integer setting
        ("val_fraction", 0),
        ("val_fraction", 1),
        ("val_fraction", -0.1),
        ("subset", "FD005"),
        ("val_cuts_per_engine", 0),
        ("cuts_per_engine", 0),
        ("cv_folds", 1),
        ("rul_cap", 0),
    ],
)
def test_invalid_value_raises(cfg: dict, key: str, bad_value: object) -> None:
    cfg[key] = bad_value
    with pytest.raises(ValueError, match=key):
        config.validate_config(cfg)


def test_missing_top_level_key_raises(cfg: dict) -> None:
    del cfg["cv_folds"]
    with pytest.raises(ValueError, match="cv_folds"):
        config.validate_config(cfg)


def test_condition_clusters_must_cover_the_subset(cfg: dict) -> None:
    del cfg["condition_clusters"][cfg["subset"]]
    with pytest.raises(ValueError, match="condition_clusters"):
        config.validate_config(cfg)


def test_invalid_deep_type_raises(cfg: dict) -> None:
    cfg["deep"]["type"] = "transformer"
    with pytest.raises(ValueError, match="deep.type"):
        config.validate_config(cfg)


def test_health_thresholds_must_be_ordered(cfg: dict) -> None:
    cfg["health_thresholds"] = {"critical": 60, "warning": 30}
    with pytest.raises(ValueError, match="critical < warning"):
        config.validate_config(cfg)


# ---------------------------------------------------------------- complexity order
def test_enabled_classical_model_missing_from_complexity_order_raises(cfg: dict) -> None:
    cfg["selection"]["complexity_order"].remove("random_forest")
    with pytest.raises(ValueError, match="random_forest"):
        config.validate_config(cfg)


def test_enabled_deep_model_missing_from_complexity_order_raises(cfg: dict) -> None:
    cfg["deep"]["enabled"] = True
    cfg["deep"]["type"] = "cnn"
    cfg["selection"]["complexity_order"].remove("deep_cnn")
    with pytest.raises(ValueError, match="deep_cnn"):
        config.validate_config(cfg)


def test_disabled_deep_model_need_not_be_in_complexity_order(cfg: dict) -> None:
    cfg["deep"]["enabled"] = False
    cfg["selection"]["complexity_order"].remove("deep_cnn")
    config.validate_config(cfg)  # must not raise


# ---------------------------------------------------------------- helpers
def test_enabled_models_adds_deep_model_but_never_reference_models(cfg: dict) -> None:
    assert config.enabled_models(cfg) == ["ridge", "random_forest", "xgboost"]
    cfg["deep"]["enabled"] = True
    cfg["deep"]["type"] = "lstm"
    assert config.deep_model_name(cfg) == "deep_lstm"
    assert config.enabled_models(cfg) == ["ridge", "random_forest", "xgboost", "deep_lstm"]
    assert "dummy_mean" not in config.enabled_models(cfg)


# ---------------------------------------------------------------- load_config and set_seed
def test_load_config_reads_a_given_path(cfg: dict, tmp_path) -> None:
    cfg["seed"] = 7
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert config.load_config(path)["seed"] == 7


def test_load_config_missing_file_raises_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        config.load_config(tmp_path / "nope.yaml")


def test_set_seed_makes_random_streams_repeatable() -> None:
    config.set_seed(5)
    first = (random.random(), float(np.random.rand()))
    config.set_seed(5)
    second = (random.random(), float(np.random.rand()))
    assert first == second
