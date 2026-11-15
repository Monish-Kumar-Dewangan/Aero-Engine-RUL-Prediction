"""Model factory and fitting helpers for the classical regressors.

Models: ridge (scaling + linear), random_forest, xgboost, and dummy_mean (a reference yardstick
that always predicts the training mean; it is never ranked and never counts as a required model).
Deep models live in deep_models.py. This is a library module (no command-line entry point).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

MODEL_NAMES = ["ridge", "random_forest", "xgboost", "dummy_mean"]


def get_model(name: str, cfg: dict, *, early_stopping: bool = False,
              n_estimators: int | None = None) -> BaseEstimator:
    """Build a FRESH, unfitted model from the config.

    early_stopping: only XGBoost uses it. When True, early_stopping_rounds is set in the XGBoost
        constructor (XGBoost >= 2.0 style); when False it is left unset. Other models ignore it.
    n_estimators: only XGBoost uses it, to apply the tree count found by early stopping.
        Random forests always use cfg["random_forest"]["n_estimators"].
    """
    if n_estimators is not None and n_estimators < 1:
        raise ValueError(f"n_estimators must be >= 1, got {n_estimators!r}")
    seed = cfg["seed"]

    if name == "ridge":
        # The scaler is inside the pipeline, so it is fitted inside every fit() call (no leakage in CV).
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=cfg["ridge"]["alpha"]))])
    if name == "random_forest":
        rf = cfg["random_forest"]
        return RandomForestRegressor(
            n_estimators=rf["n_estimators"], max_depth=rf["max_depth"],
            min_samples_leaf=rf["min_samples_leaf"], n_jobs=rf["n_jobs"], random_state=seed)
    if name == "xgboost":
        xgb = cfg["xgboost"]
        return XGBRegressor(
            n_estimators=n_estimators if n_estimators is not None else xgb["n_estimators"],
            learning_rate=xgb["learning_rate"], max_depth=xgb["max_depth"],
            subsample=xgb["subsample"], colsample_bytree=xgb["colsample_bytree"],
            objective="reg:squarederror", eval_metric="rmse", random_state=seed,
            early_stopping_rounds=xgb["early_stopping_rounds"] if early_stopping else None)
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    raise ValueError(f"Unknown model {name!r}. Choose one of {MODEL_NAMES} "
                     "(deep models such as deep_cnn are built in deep_models.py).")


def n_trees_from_best_iteration(best_iteration: int) -> int:
    """Number of trees that early stopping kept: XGBoost's best_iteration is zero-based, so add one."""
    if best_iteration < 0:
        raise ValueError(f"best_iteration must be >= 0, got {best_iteration!r}")
    return int(best_iteration) + 1


def fit_model(model: BaseEstimator, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray | None = None, y_val: np.ndarray | None = None) -> int | None:
    """Fit the model in place. Returns the XGBoost TREE COUNT when early stopping is on, else None.

    With early stopping, X_val and y_val are the evaluation set that decides when to stop: the caller
    must pass validation examples that are NOT part of the data being scored later.
    """
    if isinstance(model, XGBRegressor) and model.get_params().get("early_stopping_rounds") is not None:
        if X_val is None or y_val is None or len(X_val) == 0:
            raise ValueError("XGBoost with early stopping needs a non-empty X_val and y_val.")
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return n_trees_from_best_iteration(model.best_iteration)
    if isinstance(model, XGBRegressor):
        model.fit(X_train, y_train, verbose=False)
    else:
        model.fit(X_train, y_train)
    return None
