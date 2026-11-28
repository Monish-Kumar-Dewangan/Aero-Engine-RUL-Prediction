"""Unit tests for scripts/late_prediction_study.py."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.late_prediction_study import (
    compute_prediction_diagnostics,
    make_asymmetric_objective,
)


def test_compute_prediction_diagnostics_hand_computed() -> None:
    y_true = np.array([50.0, 20.0, 10.0, 80.0])
    # Predictions: 2 late (+10), 1 exact (0), 1 early (-10)
    y_pred = np.array([60.0, 30.0, 10.0, 70.0])

    diag = compute_prediction_diagnostics(y_true, y_pred)
    assert diag["late_share_pct"] == 50.0  # 2 out of 4 are late
    assert diag["mean_late_error"] == 10.0  # average of (+10, +10)
    # Near failure mask: y_true <= 30 -> indices 1 (20) and 2 (10).
    # True: [20, 10], Pred: [30, 10] -> errors: |30-20|=10, |10-10|=0 -> MAE = 5.0
    assert diag["near_failure_mae"] == pytest.approx(5.0)


def test_make_asymmetric_objective_gradient_and_hessian() -> None:
    obj = make_asymmetric_objective(w_late=3.0)
    y_true = np.array([10.0, 20.0])
    # Sample 0 is late (+5), sample 1 is early (-5)
    y_pred = np.array([15.0, 15.0])

    grad, hess = obj(y_true, y_pred)
    # Sample 0: d = 5 > 0 -> grad = 3.0 * 5 = 15.0, hess = 3.0
    # Sample 1: d = -5 <= 0 -> grad = -5.0, hess = 1.0
    assert grad[0] == pytest.approx(15.0)
    assert grad[1] == pytest.approx(-5.0)
    assert hess[0] == pytest.approx(3.0)
    assert hess[1] == pytest.approx(1.0)
