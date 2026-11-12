"""Regression metrics: MAE, RMSE, R2 and the NASA asymmetric score.

NASA score sign convention: d = predicted RUL - true RUL.
    d >= 0 (predicted LATE, engine would fail before the prediction): exp(d / 10) - 1
    d <  0 (predicted EARLY, a cautious error):                       exp(-d / 13) - 1
Late errors are punished harder because they are the dangerous ones.
nasa_score_sum grows with the number of samples, so compare across evaluation sets of
different sizes ONLY with nasa_score_mean. This is a library module (no command-line entry point).
"""
from __future__ import annotations

import numpy as np


def _as_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Convert to 1-D float arrays and check that they are usable; raise ValueError otherwise."""
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if true.shape != pred.shape:
        raise ValueError(f"y_true and y_pred must have the same length, got {len(true)} and {len(pred)}.")
    if len(true) == 0:
        raise ValueError("Cannot compute metrics on zero samples.")
    if not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError("y_true and y_pred must not contain NaN or infinite values.")
    return true, pred


def mae(y_true, y_pred) -> float:
    """Mean absolute error, in cycles."""
    true, pred = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(pred - true)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error, in cycles. Punishes large errors more than MAE does."""
    true, pred = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination: 1 - (sum of squared errors) / (sum of squares around the mean).

    Returns NaN when y_true is constant (one sample, or all equal), because R2 is undefined there.
    """
    true, pred = _as_arrays(y_true, y_pred)
    total = float(np.sum((true - true.mean()) ** 2))
    if total == 0.0:
        return float("nan")
    return float(1.0 - np.sum((true - pred) ** 2) / total)


def nasa_score(y_true, y_pred) -> float:
    """NASA asymmetric score, SUMMED over samples (lower is better). See the module docstring."""
    true, pred = _as_arrays(y_true, y_pred)
    d = pred - true
    per_sample = np.where(d >= 0, np.exp(d / 10.0) - 1.0, np.exp(-d / 13.0) - 1.0)
    return float(per_sample.sum())


def nasa_score_mean(y_true, y_pred) -> float:
    """NASA score divided by the number of samples: comparable across evaluation sets of any size."""
    true, _ = _as_arrays(y_true, y_pred)
    return nasa_score(y_true, y_pred) / len(true)


def evaluate_all(y_true, y_pred) -> dict:
    """All metrics at once: mae, rmse, r2, nasa_score_sum, nasa_score_mean, n_samples."""
    true, _ = _as_arrays(y_true, y_pred)
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "nasa_score_sum": nasa_score(y_true, y_pred),
        "nasa_score_mean": nasa_score_mean(y_true, y_pred),
        "n_samples": int(len(true)),
    }
