"""Project paths, configuration loading and validation, and global seeding.

Other modules must read paths as `config.METRICS_DIR` (module attribute, looked up
at call time) and NOT as `from src.config import METRICS_DIR`. The tests redirect
these paths to a temporary folder with monkeypatch, and that only works for the
first style.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

# ---------------------------------------------------------------- constants
VALID_SUBSETS = ("FD001", "FD002", "FD003", "FD004")
REQUIRED_MODELS = ("ridge", "random_forest", "xgboost")  # the course requires all three
DEEP_TYPES = ("cnn", "lstm")

_REQUIRED_KEYS = (
    "seed", "subset", "rul_cap", "window_size", "constant_std_threshold",
    "condition_clusters", "val_fraction", "cv_folds", "cuts_per_engine",
    "val_cuts_per_engine", "cut_min_history", "models", "allow_partial_models",
    "reference_models", "selection", "ridge", "random_forest", "xgboost",
    "tuning", "deep", "health_thresholds",
)


# ---------------------------------------------------------------- small helpers
def _is_number(value: Any) -> bool:
    """True for int or float, but not bool (bool is a subclass of int in Python)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_int(cfg: dict, key: str, minimum: int) -> None:
    """Raise ValueError unless cfg[key] is an integer >= minimum."""
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"config.{key} must be an integer >= {minimum}, got {value!r}")


def deep_model_name(cfg: dict) -> str:
    """Name of the optional deep model: deep_cnn or deep_lstm."""
    return f"deep_{cfg['deep']['type']}"


def enabled_models(cfg: dict) -> list[str]:
    """Models that are trained AND ranked: cfg['models'] plus the deep model if enabled.

    Reference models (dummy_mean) are deliberately not included.
    """
    names = list(cfg["models"])
    if cfg["deep"]["enabled"]:
        names.append(deep_model_name(cfg))
    return names


# ---------------------------------------------------------------- validation
def validate_config(cfg: dict) -> None:
    """Check a config dict against the project rules. Raises ValueError on the first problem."""
    missing_keys = [k for k in _REQUIRED_KEYS if k not in cfg]
    if missing_keys:
        raise ValueError(f"config is missing required key(s): {', '.join(missing_keys)}")

    if cfg["subset"] not in VALID_SUBSETS:
        raise ValueError(f"config.subset must be one of {VALID_SUBSETS}, got {cfg['subset']!r}")
    _check_int(cfg, "window_size", 2)
    if not _is_number(cfg["rul_cap"]) or cfg["rul_cap"] <= 0:
        raise ValueError(f"config.rul_cap must be a number > 0, got {cfg['rul_cap']!r}")
    if not _is_number(cfg["val_fraction"]) or not 0 < cfg["val_fraction"] < 1:
        raise ValueError(f"config.val_fraction must be strictly between 0 and 1, got {cfg['val_fraction']!r}")
    _check_int(cfg, "cv_folds", 2)
    _check_int(cfg, "cuts_per_engine", 1)
    _check_int(cfg, "val_cuts_per_engine", 1)

    # The code later looks up condition_clusters[subset], so it must exist.
    clusters = cfg["condition_clusters"].get(cfg["subset"])
    if not isinstance(clusters, int) or isinstance(clusters, bool) or clusters < 1:
        raise ValueError(f"config.condition_clusters needs an integer >= 1 for {cfg['subset']}, got {clusters!r}")

    deep = cfg["deep"]
    if deep.get("type") not in DEEP_TYPES:
        raise ValueError(f"config.deep.type must be one of {DEEP_TYPES}, got {deep.get('type')!r}")

    thresholds = cfg["health_thresholds"]
    if not thresholds["critical"] < thresholds["warning"]:
        raise ValueError("config.health_thresholds needs critical < warning")

    # Required models: all three, unless the user explicitly allows a partial run.
    missing_models = [m for m in REQUIRED_MODELS if m not in cfg["models"]]
    if missing_models:
        message = f"config.models is missing required model(s): {', '.join(missing_models)}"
        if not cfg["allow_partial_models"]:
            raise ValueError(message + ". The course requires all three; set allow_partial_models: true to override.")
        logger.warning("LOUD WARNING: %s. The course requires ridge, random_forest AND xgboost.", message)

    # Every enabled model must have a place in the predeclared simplicity ordering.
    order = cfg["selection"]["complexity_order"]
    not_ordered = [m for m in enabled_models(cfg) if m not in order]
    if not_ordered:
        raise ValueError(f"enabled model(s) not listed in selection.complexity_order: {', '.join(not_ordered)}")


# ---------------------------------------------------------------- public API
def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml (or `path`), validate it, and return it as a dict."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}. Run from the project root or pass a path.")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping of settings.")
    validate_config(cfg)
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python's random, numpy and (only if installed) torch.

    sklearn and xgboost have no global seed: every model gets random_state=seed
    explicitly in src/models.py.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # optional dependency, imported lazily
    except ImportError:
        return
    torch.manual_seed(seed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    loaded = load_config()
    logger.info("Config OK. subset=%s, models=%s", loaded["subset"], enabled_models(loaded))
