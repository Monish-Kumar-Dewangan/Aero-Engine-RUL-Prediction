"""Tests for src/metrics.py: hand-computed values and the NASA score's asymmetry."""
from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import metrics

# A small worked example. Errors (pred - true) are [-0.5, +0.5, 0, +1].
Y_TRUE = [3.0, -0.5, 2.0, 7.0]
Y_PRED = [2.5, 0.0, 2.0, 8.0]


# ---------------------------------------------------------------- MAE, RMSE, R2 by hand
def test_mae_by_hand() -> None:
    # (0.5 + 0.5 + 0 + 1) / 4
    assert metrics.mae(Y_TRUE, Y_PRED) == pytest.approx(0.5)


def test_rmse_by_hand() -> None:
    # sqrt((0.25 + 0.25 + 0 + 1) / 4) = sqrt(0.375)
    assert metrics.rmse(Y_TRUE, Y_PRED) == pytest.approx(math.sqrt(0.375))


def test_r2_by_hand() -> None:
    # mean(y_true) = 2.875; SS_tot = 0.015625 + 11.390625 + 0.765625 + 17.015625 = 29.1875
    # SS_res = 1.5, so R2 = 1 - 1.5 / 29.1875
    assert metrics.r2(Y_TRUE, Y_PRED) == pytest.approx(1 - 1.5 / 29.1875)


def test_perfect_prediction_scores() -> None:
    result = metrics.evaluate_all([10, 20, 30], [10, 20, 30])
    assert result["mae"] == 0 and result["rmse"] == 0
    assert result["r2"] == 1
    assert result["nasa_score_sum"] == 0 and result["nasa_score_mean"] == 0


def test_predicting_the_mean_gives_r2_of_zero() -> None:
    y_true = [10.0, 20.0, 30.0]
    assert metrics.r2(y_true, [20.0, 20.0, 20.0]) == pytest.approx(0.0)


def test_r2_is_nan_when_y_true_is_constant() -> None:
    assert math.isnan(metrics.r2([5.0, 5.0, 5.0], [4.0, 5.0, 6.0]))
    assert math.isnan(metrics.r2([5.0], [4.0]))


def test_rmse_is_never_below_mae() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.uniform(0, 125, size=200)
    y_pred = y_true + rng.normal(0, 8, size=200)
    assert metrics.rmse(y_true, y_pred) >= metrics.mae(y_true, y_pred)


def test_mae_rmse_r2_agree_with_scikit_learn() -> None:
    rng = np.random.default_rng(1)
    y_true = rng.uniform(0, 125, size=300)
    y_pred = y_true + rng.normal(0, 10, size=300)
    assert metrics.mae(y_true, y_pred) == pytest.approx(mean_absolute_error(y_true, y_pred))
    assert metrics.rmse(y_true, y_pred) == pytest.approx(mean_squared_error(y_true, y_pred) ** 0.5)
    assert metrics.r2(y_true, y_pred) == pytest.approx(r2_score(y_true, y_pred))


# ---------------------------------------------------------------- NASA score
def test_nasa_score_by_hand() -> None:
    # d = pred - true = [-0.5, +0.5, 0, +1]: one early, two late, one exact.
    expected = (math.exp(0.5 / 13) - 1) + (math.exp(0.5 / 10) - 1) + 0.0 + (math.exp(1 / 10) - 1)
    assert metrics.nasa_score(Y_TRUE, Y_PRED) == pytest.approx(expected)


def test_nasa_score_exact_formula_for_single_late_and_early_errors() -> None:
    assert metrics.nasa_score([50.0], [60.0]) == pytest.approx(math.exp(10 / 10) - 1)  # late by 10
    assert metrics.nasa_score([50.0], [40.0]) == pytest.approx(math.exp(10 / 13) - 1)  # early by 10
    assert metrics.nasa_score([50.0], [50.0]) == 0.0


@pytest.mark.parametrize("error_size", [1.0, 5.0, 10.0, 30.0])
def test_nasa_score_punishes_late_more_than_equally_large_early(error_size: float) -> None:
    true = 60.0
    late = metrics.nasa_score([true], [true + error_size])
    early = metrics.nasa_score([true], [true - error_size])
    assert late > early > 0


def test_nasa_score_grows_with_error_size_on_each_side() -> None:
    assert metrics.nasa_score([50.0], [70.0]) > metrics.nasa_score([50.0], [60.0]) > 0
    assert metrics.nasa_score([50.0], [30.0]) > metrics.nasa_score([50.0], [40.0]) > 0


def test_nasa_score_is_a_sum_over_samples() -> None:
    single = metrics.nasa_score([50.0], [60.0])
    assert metrics.nasa_score([50.0] * 4, [60.0] * 4) == pytest.approx(4 * single)


def test_nasa_score_mean_equals_sum_divided_by_n() -> None:
    total = metrics.nasa_score(Y_TRUE, Y_PRED)
    assert metrics.nasa_score_mean(Y_TRUE, Y_PRED) == pytest.approx(total / len(Y_TRUE))


def test_nasa_score_mean_does_not_grow_with_sample_count() -> None:
    """The reason nasa_score_mean exists: the sum scales with n, the mean does not."""
    small = metrics.evaluate_all([50.0] * 10, [60.0] * 10)
    large = metrics.evaluate_all([50.0] * 100, [60.0] * 100)
    assert large["nasa_score_sum"] == pytest.approx(10 * small["nasa_score_sum"])
    assert large["nasa_score_mean"] == pytest.approx(small["nasa_score_mean"])


# ---------------------------------------------------------------- evaluate_all
def test_evaluate_all_has_the_contract_keys_and_consistent_values() -> None:
    result = metrics.evaluate_all(Y_TRUE, Y_PRED)
    assert set(result) == {"mae", "rmse", "r2", "nasa_score_sum", "nasa_score_mean", "n_samples"}
    assert result["n_samples"] == 4 and isinstance(result["n_samples"], int)
    assert result["mae"] == pytest.approx(metrics.mae(Y_TRUE, Y_PRED))
    assert result["nasa_score_sum"] == pytest.approx(metrics.nasa_score(Y_TRUE, Y_PRED))
    assert result["nasa_score_mean"] == pytest.approx(result["nasa_score_sum"] / result["n_samples"])


def test_inputs_may_be_lists_arrays_or_columns() -> None:
    from_list = metrics.evaluate_all(Y_TRUE, Y_PRED)
    from_array = metrics.evaluate_all(np.array(Y_TRUE), np.array(Y_PRED))
    from_column = metrics.evaluate_all(np.array(Y_TRUE).reshape(-1, 1), np.array(Y_PRED).reshape(-1, 1))
    assert from_list == from_array == from_column


# ---------------------------------------------------------------- bad input
@pytest.mark.parametrize(
    ("y_true", "y_pred", "message"),
    [
        ([1.0, 2.0], [1.0], "same length"),
        ([], [], "zero samples"),
        ([1.0, np.nan], [1.0, 2.0], "NaN or infinite"),
        ([1.0, 2.0], [np.inf, 2.0], "NaN or infinite"),
    ],
)
def test_bad_inputs_raise_a_clear_error_in_every_metric(y_true, y_pred, message: str) -> None:
    for function in (metrics.mae, metrics.rmse, metrics.r2, metrics.nasa_score,
                     metrics.nasa_score_mean, metrics.evaluate_all):
        with pytest.raises(ValueError, match=message):
            function(y_true, y_pred)
