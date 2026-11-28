"""Unit tests for split-conformal prediction intervals in src/uncertainty.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, uncertainty


def test_conformal_quantile_finite_sample_correction() -> None:
    # 9 residuals: 1, 2, 3, 4, 5, 6, 7, 8, 9
    residuals = np.arange(1, 10, dtype=float)
    # n=9, 1-alpha=0.8 -> ceil((9+1)*0.8) = ceil(8) = 8 -> 8th sorted element is 8.0
    q80 = uncertainty.compute_conformal_quantile(residuals, alpha=0.20)
    assert q80 == 8.0

    # 1-alpha=0.9 -> ceil((9+1)*0.9) = ceil(9) = 9 -> 9th sorted element is 9.0
    q90 = uncertainty.compute_conformal_quantile(residuals, alpha=0.10)
    assert q90 == 9.0


def test_conformal_coverage_on_synthetic_data() -> None:
    rng = np.random.default_rng(42)
    # Generate 2,000 synthetic exchangeable residuals from normal distribution
    n_cal = 2000
    n_test = 2000
    noise_cal = np.abs(rng.normal(0, 10, size=n_cal))
    noise_test = rng.normal(0, 10, size=n_test)

    # 80% and 90% intervals
    q80 = uncertainty.compute_conformal_quantile(noise_cal, alpha=0.20)
    q90 = uncertainty.compute_conformal_quantile(noise_cal, alpha=0.10)

    y_test_pred = np.full(n_test, 60.0)
    y_test_true = y_test_pred + noise_test

    lo80, hi80 = uncertainty.predict_intervals(y_test_pred, q80, rul_cap=125.0)
    lo90, hi90 = uncertainty.predict_intervals(y_test_pred, q90, rul_cap=125.0)

    cov80 = uncertainty.evaluate_coverage(y_test_true, y_test_pred, lo80, hi80)["coverage"]
    cov90 = uncertainty.evaluate_coverage(y_test_true, y_test_pred, lo90, hi90)["coverage"]

    # Conformal guarantee on exchangeable test samples: coverage is near 0.80 and 0.90
    assert 0.77 <= cov80 <= 0.83, f"Expected ~80% coverage, got {cov80:.3f}"
    assert 0.87 <= cov90 <= 0.93, f"Expected ~90% coverage, got {cov90:.3f}"


def test_predict_intervals_clipping_bounds() -> None:
    # Scalar prediction near boundaries
    lo, hi = uncertainty.predict_intervals(5.0, quantile_val=10.0, rul_cap=125.0)
    assert lo == 0.0
    assert hi == 15.0

    lo_high, hi_high = uncertainty.predict_intervals(120.0, quantile_val=10.0, rul_cap=125.0)
    assert lo_high == 110.0
    assert hi_high == 125.0

    # Array prediction
    preds = np.array([-5.0, 50.0, 130.0])
    lo_arr, hi_arr = uncertainty.predict_intervals(preds, quantile_val=15.0, rul_cap=125.0)
    assert (lo_arr >= 0.0).all()
    assert (hi_arr <= 125.0).all()
    assert np.allclose(lo_arr, [0.0, 35.0, 115.0])
    assert np.allclose(hi_arr, [10.0, 65.0, 125.0])


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError, match="at least one finite number"):
        uncertainty.compute_conformal_quantile([], alpha=0.10)

    with pytest.raises(ValueError, match="alpha must be in"):
        uncertainty.compute_conformal_quantile([1.0, 2.0], alpha=0.0)

    with pytest.raises(ValueError, match="alpha must be in"):
        uncertainty.compute_conformal_quantile([1.0, 2.0], alpha=1.0)

    with pytest.raises(ValueError, match="quantile_val must be non-negative"):
        uncertainty.predict_intervals(50.0, quantile_val=-1.0)


def test_calibrate_from_oof_file(tmp_path) -> None:
    oof_file = tmp_path / "oof_cut_FD001_model.csv"
    df = pd.DataFrame({
        "y_true": [10.0, 20.0, 30.0, 40.0, 50.0],
        "y_pred": [12.0, 18.0, 35.0, 38.0, 48.0],
    })
    df.to_csv(oof_file, index=False)

    q80 = uncertainty.calibrate_from_oof("FD001", "model", metrics_dir=tmp_path, alpha=0.20)
    assert q80 > 0.0

    real_dir = config.PROJECT_ROOT / "reports" / "metrics"
    if (real_dir / "oof_cut_FD001_random_forest.csv").is_file():
        q80_rf = uncertainty.calibrate_from_oof("FD001", "random_forest", metrics_dir=real_dir, alpha=0.20)
        q90_rf = uncertainty.calibrate_from_oof("FD001", "random_forest", metrics_dir=real_dir, alpha=0.10)
        assert 0.0 < q80_rf < q90_rf


def test_evaluate_coverage_metrics() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0])
    lower = np.array([5.0, 15.0, 25.0, 45.0])  # 3 of 4 inside
    upper = np.array([15.0, 25.0, 35.0, 55.0])

    res = uncertainty.evaluate_coverage(y_true, y_pred, lower, upper)
    assert res["n_samples"] == 4
    assert res["coverage"] == 0.75
    assert res["mean_width"] == 10.0
    assert res["median_width"] == 10.0
