"""Split-conformal prediction intervals for RUL estimation (Rule R1, R2, R4).

Calibrated strictly from saved CV out-of-fold residuals (oof_cut / oof_window),
never from test data. Provides 80% and 90% confidence intervals clipped to [0, cap].
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def compute_conformal_quantile(residuals: np.ndarray | pd.Series | Sequence[float],
                               alpha: float = 0.10) -> float:
    """Compute standard split-conformal calibration quantile for coverage 1 - alpha.

    Uses finite-sample correction: ceil((n + 1) * (1 - alpha)) / n.
    Residuals must be non-negative non-conformity scores (e.g. absolute errors |y_true - y_pred|).
    """
    res = np.asarray(residuals, dtype=float)
    res = res[np.isfinite(res)]
    n = len(res)
    if n == 0:
        raise ValueError("residuals must contain at least one finite number.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    # Standard conformal quantile index: ceil((n + 1) * (1 - alpha)) / n
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(n, max(1, k))
    sorted_res = np.sort(res)
    return float(sorted_res[k - 1])


def predict_intervals(y_pred: np.ndarray | pd.Series | float,
                      quantile_val: float,
                      rul_cap: float = 125.0) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Produce split-conformal prediction interval [lower, upper] clipped to [0, rul_cap]."""
    if quantile_val < 0:
        raise ValueError(f"quantile_val must be non-negative, got {quantile_val}")

    if isinstance(y_pred, (int, float, np.floating)):
        lower = float(np.clip(y_pred - quantile_val, 0.0, rul_cap))
        upper = float(np.clip(y_pred + quantile_val, 0.0, rul_cap))
        return lower, upper

    arr = np.asarray(y_pred, dtype=float)
    lower = np.clip(arr - quantile_val, 0.0, rul_cap)
    upper = np.clip(arr + quantile_val, 0.0, rul_cap)
    return lower, upper


def calibrate_from_oof(subset: str,
                       model_name: str,
                       metrics_dir: Path | None = None,
                       unit: str = "cut",
                       alpha: float = 0.10) -> float:
    """Calibrate conformal quantile from saved CV out-of-fold residuals for a subset and model.

    Calibration uses OOF data only (unit='cut' for oof_cut, unit='window' for oof_window).
    """
    folder = metrics_dir or config.METRICS_DIR
    prefix = "oof_cut" if unit == "cut" else "oof_window"
    path = folder / f"{prefix}_{subset}_{model_name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"OOF calibration file {path.name} not found in {folder}.")

    df = pd.read_csv(path)
    if "y_true" not in df.columns or "y_pred" not in df.columns:
        raise ValueError(f"OOF file {path.name} missing required columns 'y_true' or 'y_pred'.")

    abs_errors = np.abs(df["y_true"].to_numpy(dtype=float) - df["y_pred"].to_numpy(dtype=float))
    return compute_conformal_quantile(abs_errors, alpha=alpha)


def evaluate_coverage(y_true: np.ndarray | pd.Series | Sequence[float],
                      y_pred: np.ndarray | pd.Series | Sequence[float],
                      lower: np.ndarray | pd.Series | Sequence[float],
                      upper: np.ndarray | pd.Series | Sequence[float]) -> dict[str, float]:
    """Measure empirical coverage and interval widths."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lo) & np.isfinite(hi)
    if not mask.any():
        return {"n_samples": 0, "coverage": float("nan"), "mean_width": float("nan"), "median_width": float("nan")}

    yt, lo, hi = yt[mask], lo[mask], hi[mask]
    inside = (yt >= lo) & (yt <= hi)
    widths = hi - lo

    return {
        "n_samples": int(len(yt)),
        "coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }
