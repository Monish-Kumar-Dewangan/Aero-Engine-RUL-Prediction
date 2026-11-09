"""Tests for src/data_loader.py (all on synthetic data from conftest.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, data_loader as dl


def _tiny_frame() -> pd.DataFrame:
    """Engine 1 has 5 cycles, engine 2 has 3 cycles (only the columns add_rul needs)."""
    return pd.DataFrame({
        "unit_id": [1, 1, 1, 1, 1, 2, 2, 2],
        "cycle": [1, 2, 3, 4, 5, 1, 2, 3],
        "sensor_1": np.arange(8, dtype=float),
    })


# ---------------------------------------------------------------- loading files
def test_load_train_has_expected_columns_and_dtypes(train_df: pd.DataFrame) -> None:
    assert list(train_df.columns) == dl.ALL_COLS
    assert len(dl.ALL_COLS) == 26
    assert train_df["unit_id"].dtype == "int64"
    assert train_df["cycle"].dtype == "int64"
    assert all(train_df[col].dtype == "float64" for col in dl.SETTING_COLS + dl.SENSOR_COLS)


def test_load_train_engine_lengths_come_from_the_file(train_df: pd.DataFrame, raw_files: dict) -> None:
    lengths = train_df.groupby("unit_id")["cycle"].max().to_dict()
    assert lengths == raw_files["train_lengths"]
    assert train_df["unit_id"].nunique() == raw_files["n_train"]  # counts derived, never hardcoded
    # Sorted by engine, then cycle.
    assert train_df.equals(train_df.sort_values(["unit_id", "cycle"]).reset_index(drop=True))


def test_load_test_and_rul_file(raw_files: dict) -> None:
    test = dl.load_test(raw_files["subset"])
    rul = dl.load_test_rul(raw_files["subset"])
    assert test["unit_id"].nunique() == raw_files["n_test"] == len(rul)
    np.testing.assert_array_equal(rul, raw_files["test_rul"])


def test_missing_file_error_points_to_check_data() -> None:
    # No files were written, so RAW_DIR (redirected to tmp) is empty.
    with pytest.raises(FileNotFoundError, match=r"check_data\.py"):
        dl.load_train("FD001")
    with pytest.raises(FileNotFoundError, match=r"check_data\.py"):
        dl.load_test_rul("FD001")


def test_invalid_subset_raises() -> None:
    with pytest.raises(ValueError, match="subset"):
        dl.load_train("FD009")


def test_wrong_column_count_raises() -> None:
    (config.RAW_DIR / "train_FD001.txt").write_text("1 1 0.1 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="4 columns, expected 26"):
        dl.load_train("FD001")


def test_duplicate_rows_raise(raw_files: dict) -> None:
    path = config.RAW_DIR / "train_FD001.txt"
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(first_line + "\n")  # same (unit_id, cycle) again
    with pytest.raises(ValueError, match="duplicate"):
        dl.load_train("FD001")


def test_rul_file_with_two_columns_raises() -> None:
    (config.RAW_DIR / "RUL_FD001.txt").write_text("10 1\n20 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one numeric column"):
        dl.load_test_rul("FD001")


# ---------------------------------------------------------------- add_rul
def test_add_rul_values_and_capping() -> None:
    labelled = dl.add_rul(_tiny_frame(), cap=3)
    # Engine 1 (5 cycles): uncapped 4,3,2,1,0 -> capped at 3. Engine 2 (3 cycles): 2,1,0.
    assert labelled["rul"].tolist() == [3.0, 3.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0]


def test_add_rul_large_cap_leaves_values_uncapped() -> None:
    labelled = dl.add_rul(_tiny_frame(), cap=1000)
    assert labelled["rul"].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0]


def test_add_rul_does_not_mutate_input() -> None:
    frame = _tiny_frame()
    snapshot = frame.copy()
    dl.add_rul(frame, cap=3)
    assert frame.equals(snapshot)
    assert "rul" not in frame.columns


def test_add_rul_does_not_depend_on_row_order() -> None:
    frame = _tiny_frame()
    shuffled = frame.sample(frac=1.0, random_state=0)
    expected = dl.add_rul(frame, cap=3).set_index(["unit_id", "cycle"])["rul"]
    actual = dl.add_rul(shuffled, cap=3).set_index(["unit_id", "cycle"])["rul"]
    assert actual.sort_index().equals(expected.sort_index())


@pytest.mark.parametrize("bad_cap", [0, -5])
def test_add_rul_rejects_non_positive_cap(bad_cap: float) -> None:
    with pytest.raises(ValueError, match="cap"):
        dl.add_rul(_tiny_frame(), cap=bad_cap)


def test_add_rul_on_synthetic_engines(train_df: pd.DataFrame, small_cfg: dict) -> None:
    cap = small_cfg["rul_cap"]
    labelled = dl.add_rul(train_df, cap=cap)
    assert labelled["rul"].max() <= cap
    for _, engine in labelled.groupby("unit_id"):
        assert engine["rul"].iloc[-1] == 0  # failure happens at the last cycle
        length = len(engine)
        assert engine["rul"].iloc[0] == min(length - 1, cap)


def test_add_uncapped_rul_values_and_no_mutation() -> None:
    frame = _tiny_frame()
    snapshot = frame.copy()
    result = dl.add_uncapped_rul(frame)
    assert result["rul_uncapped"].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0]
    assert frame.equals(snapshot)


# ---------------------------------------------------------------- split_engines
def test_split_engines_is_disjoint_and_complete(train_df: pd.DataFrame) -> None:
    ids = train_df["unit_id"].unique()
    cv_ids, val_ids = dl.split_engines(ids, 0.25, seed=42)
    assert set(cv_ids).isdisjoint(val_ids)
    assert set(cv_ids) | set(val_ids) == set(ids)
    assert len(val_ids) == 5 and len(cv_ids) == 15  # 25% of 20 engines


def test_split_engines_is_seeded() -> None:
    ids = np.arange(1, 41)
    first = dl.split_engines(ids, 0.2, seed=7)
    again = dl.split_engines(ids, 0.2, seed=7)
    other = dl.split_engines(ids, 0.2, seed=8)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    assert not np.array_equal(first[1], other[1])  # a different seed gives a different pool


def test_split_engines_returns_sorted_arrays() -> None:
    cv_ids, val_ids = dl.split_engines(np.arange(1, 31), 0.2, seed=1)
    assert list(cv_ids) == sorted(cv_ids)
    assert list(val_ids) == sorted(val_ids)


def test_split_engines_accepts_row_level_ids(train_df: pd.DataFrame) -> None:
    """Passing the whole unit_id column (with repeats per cycle) still splits ENGINES, not rows."""
    cv_ids, val_ids = dl.split_engines(train_df["unit_id"].to_numpy(), 0.25, seed=3)
    assert len(cv_ids) + len(val_ids) == train_df["unit_id"].nunique()


def test_split_engines_keeps_both_pools_non_empty() -> None:
    cv_ids, val_ids = dl.split_engines([1, 2], 0.01, seed=0)
    assert len(cv_ids) == 1 and len(val_ids) == 1
    cv_ids, val_ids = dl.split_engines([1, 2, 3], 0.99, seed=0)
    assert len(cv_ids) >= 1 and len(val_ids) >= 1


@pytest.mark.parametrize("bad_fraction", [0, 1, -0.2, 1.5])
def test_split_engines_rejects_bad_fraction(bad_fraction: float) -> None:
    with pytest.raises(ValueError, match="val_fraction"):
        dl.split_engines(np.arange(10), bad_fraction, seed=0)


def test_split_engines_needs_two_engines() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        dl.split_engines([5], 0.5, seed=0)


# ---------------------------------------------------------------- align_test_rul
def test_align_test_rul_follows_ascending_unit_id_order() -> None:
    # Rows deliberately listed with engine 3 first: alignment must still be by sorted unit_id.
    test_df = pd.DataFrame({"unit_id": [3, 3, 1, 2, 2], "cycle": [1, 2, 1, 1, 2]})
    aligned = dl.align_test_rul(test_df, np.array([10, 20, 30]))
    assert list(aligned.columns) == ["unit_id", "rul_true_uncapped"]
    assert aligned["unit_id"].tolist() == [1, 2, 3]
    assert aligned["rul_true_uncapped"].tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize("n_values", [2, 4])
def test_align_test_rul_count_mismatch_raises(n_values: int) -> None:
    test_df = pd.DataFrame({"unit_id": [1, 2, 3], "cycle": [1, 1, 1]})
    with pytest.raises(ValueError, match="3 engines but the RUL file has"):
        dl.align_test_rul(test_df, np.arange(n_values))


def test_align_test_rul_uses_the_file_not_the_observed_cycles(raw_files: dict) -> None:
    """Test engines are truncated before failure: truth must come from the RUL file only."""
    test_df = dl.load_test(raw_files["subset"])
    aligned = dl.align_test_rul(test_df, dl.load_test_rul(raw_files["subset"]))
    np.testing.assert_array_equal(aligned["rul_true_uncapped"].to_numpy(), raw_files["test_rul"])
    # Engine 1 was cut after 5 cycles but its true RUL is far larger than 5 - 5 = 0.
    assert (test_df["unit_id"] == 1).sum() == 5
    assert aligned.loc[aligned["unit_id"] == 1, "rul_true_uncapped"].iloc[0] > 5
