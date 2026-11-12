"""Tests for src/features.py (all on synthetic data from conftest.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_loader as dl
from src import features as ft
from src.preprocessing import Preprocessor


def _tiny_frame() -> pd.DataFrame:
    """Engine 1 has 5 cycles, engine 2 has 3. Column 'a' = 10*unit + cycle, 'b' = 100*unit + cycle."""
    rows = [(u, c, 10 * u + c, 100 * u + c) for u, n in ((1, 5), (2, 3)) for c in range(1, n + 1)]
    frame = pd.DataFrame(rows, columns=["unit_id", "cycle", "a", "b"])
    frame["rul"] = frame.groupby("unit_id")["cycle"].transform("max") - frame["cycle"]
    return frame


# ---------------------------------------------------------------- make_windows
def test_make_windows_shapes_and_meta() -> None:
    frame = _tiny_frame()
    x_seq, meta = ft.make_windows(frame, ["a", "b"], window_size=3)
    assert x_seq.shape == (8, 3, 2)  # one window per row: 5 + 3
    assert list(meta.columns) == ["unit_id", "cycle", "rul"]
    assert meta["unit_id"].tolist() == [1, 1, 1, 1, 1, 2, 2, 2]
    assert meta["cycle"].tolist() == [1, 2, 3, 4, 5, 1, 2, 3]
    assert x_seq.flags["C_CONTIGUOUS"]


def test_make_windows_edge_pads_at_the_start_with_the_first_row() -> None:
    x_seq, _ = ft.make_windows(_tiny_frame(), ["a"], window_size=3)
    assert x_seq[0, :, 0].tolist() == [11, 11, 11]  # cycle 1: only one real row
    assert x_seq[1, :, 0].tolist() == [11, 11, 12]  # cycle 2: one padded row
    assert x_seq[2, :, 0].tolist() == [11, 12, 13]  # cycle 3: first full window
    assert x_seq[4, :, 0].tolist() == [13, 14, 15]  # cycle 5, window ends at the current cycle


def test_windows_do_not_cross_engine_boundaries() -> None:
    x_seq, _ = ft.make_windows(_tiny_frame(), ["a"], window_size=3)
    assert x_seq[5, :, 0].tolist() == [21, 21, 21]  # engine 2, cycle 1: padded with ITS first row
    assert x_seq[6, :, 0].tolist() == [21, 21, 22]


def test_windows_are_causal_changing_the_future_never_changes_the_past() -> None:
    frame = _tiny_frame()
    changed = frame.copy()
    changed.loc[(changed["unit_id"] == 1) & (changed["cycle"] == 4), "a"] = -999.0
    before, _ = ft.make_windows(frame, ["a", "b"], window_size=3)
    after, _ = ft.make_windows(changed, ["a", "b"], window_size=3)
    np.testing.assert_array_equal(before[:3], after[:3])  # cycles 1-3 never see cycle 4
    assert not np.array_equal(before[3], after[3])         # cycle 4 and 5 do
    assert not np.array_equal(before[4], after[4])
    np.testing.assert_array_equal(before[5:], after[5:])   # engine 2 untouched


def test_make_windows_ignores_input_row_order_and_does_not_mutate() -> None:
    frame = _tiny_frame()
    snapshot = frame.copy()
    shuffled = frame.sample(frac=1.0, random_state=0)
    x_a, meta_a = ft.make_windows(frame, ["a", "b"], window_size=3)
    x_b, meta_b = ft.make_windows(shuffled, ["a", "b"], window_size=3)
    np.testing.assert_array_equal(x_a, x_b)
    assert meta_a.equals(meta_b)
    assert frame.equals(snapshot)


def test_make_windows_meta_has_no_rul_when_the_column_is_absent() -> None:
    _, meta = ft.make_windows(_tiny_frame().drop(columns="rul"), ["a"], window_size=3)
    assert list(meta.columns) == ["unit_id", "cycle"]


def test_make_windows_on_synthetic_engines(train_df: pd.DataFrame, small_cfg: dict) -> None:
    cols = dl.SENSOR_COLS[:4]
    x_seq, meta = ft.make_windows(train_df, cols, small_cfg["window_size"])
    assert x_seq.shape == (len(train_df), small_cfg["window_size"], 4)  # n_windows derived from the data
    assert len(meta) == len(train_df)


# ---------------------------------------------------------------- window_stats
def test_window_stats_hand_computed_values() -> None:
    x_seq = np.array([[[1.0], [2.0], [4.0]]])  # one window, one sensor, three time steps
    flat, names = ft.window_stats(x_seq, ["s"])
    assert names == ["s_mean", "s_std", "s_min", "s_max", "s_slope", "s_last"]
    mean, std, low, high, slope, last = flat[0]
    assert mean == pytest.approx(7 / 3)
    assert std == pytest.approx(np.std([1.0, 2.0, 4.0]))  # population std (ddof=0)
    assert (low, high, last) == (1.0, 4.0, 4.0)
    assert slope == pytest.approx(1.5)  # with three time steps the slope is exactly (last - first) / 2


def test_window_stats_slope_matches_numpy_polyfit() -> None:
    rng = np.random.default_rng(0)
    x_seq = rng.normal(size=(6, 30, 3))
    flat, names = ft.window_stats(x_seq, ["a", "b", "c"])
    assert flat.shape == (6, 18)
    assert names[:6] == [f"a_{stat}" for stat in ft.STAT_NAMES]
    for window in range(6):
        for sensor in range(3):
            expected = np.polyfit(np.arange(30), x_seq[window, :, sensor], 1)[0]
            assert flat[window, sensor * 6 + 4] == pytest.approx(expected)


def test_window_stats_slope_of_a_perfect_ramp_and_a_flat_line() -> None:
    ramp = np.arange(10, dtype=float)[None, :, None] * 2.0 + 5.0
    flat_line = np.full((1, 10, 1), 3.0)
    assert ft.window_stats(ramp, ["s"])[0][0, 4] == pytest.approx(2.0)
    assert ft.window_stats(flat_line, ["s"])[0][0, 4] == pytest.approx(0.0)


def test_window_stats_rejects_wrong_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        ft.window_stats(np.zeros((4, 5, 3)), ["only_one"])
    with pytest.raises(ValueError, match="shape"):
        ft.window_stats(np.zeros((4, 5)), ["a"])


# ---------------------------------------------------------------- last_window_per_engine
def test_last_window_per_engine_matches_the_last_full_window_of_each_engine() -> None:
    frame = _tiny_frame()
    last, unit_ids = ft.last_window_per_engine(frame, ["a", "b"], window_size=3)
    every, meta = ft.make_windows(frame, ["a", "b"], window_size=3)
    last_rows = meta.groupby("unit_id").tail(1).index
    assert unit_ids.tolist() == [1, 2]
    assert last.shape == (2, 3, 2)
    np.testing.assert_array_equal(last, every[last_rows])


# ---------------------------------------------------------------- build_dataset
def test_build_dataset_flat_and_sequence_shapes() -> None:
    frame = _tiny_frame()
    x_flat, y, meta, names = ft.build_dataset(frame, ["a", "b"], 3, flat=True)
    assert x_flat.shape == (8, 12) and len(names) == 12  # 2 sensors * 6 statistics
    assert y.tolist() == frame["rul"].tolist() and y.dtype == float
    assert len(meta) == 8

    x_seq, y_seq, _, names_seq = ft.build_dataset(frame, ["a", "b"], 3, flat=False)
    assert x_seq.shape == (8, 3, 2)
    assert names_seq == ["a", "b"]
    np.testing.assert_array_equal(y, y_seq)


def test_build_dataset_last_only_gives_one_row_per_engine() -> None:
    x, y, meta, _ = ft.build_dataset(_tiny_frame(), ["a", "b"], 3, flat=True, last_only=True)
    assert x.shape == (2, 12)
    assert meta["unit_id"].tolist() == [1, 2]
    assert meta["cycle"].tolist() == [5, 3]  # each engine's last cycle
    assert y.tolist() == [0.0, 0.0]


def test_build_dataset_without_rul_returns_none_labels() -> None:
    _, y, meta, _ = ft.build_dataset(_tiny_frame().drop(columns="rul"), ["a"], 3, flat=True)
    assert y is None
    assert list(meta.columns) == ["unit_id", "cycle"]


@pytest.mark.parametrize("forbidden", ["unit_id", "cycle", "rul"])
def test_build_dataset_rejects_identifier_and_label_columns_as_features(forbidden: str) -> None:
    with pytest.raises(ValueError, match="never features"):
        ft.build_dataset(_tiny_frame(), ["a", forbidden], 3, flat=True)


def test_build_dataset_rejects_bad_inputs() -> None:
    frame = _tiny_frame()
    with pytest.raises(ValueError, match="missing"):
        ft.build_dataset(frame, ["not_a_column"], 3, flat=True)
    with pytest.raises(ValueError, match="window_size"):
        ft.build_dataset(frame, ["a"], 1, flat=True)
    with pytest.raises(ValueError, match="empty"):
        ft.build_dataset(frame, [], 3, flat=True)
    with pytest.raises(ValueError, match="empty"):
        ft.build_dataset(frame.iloc[0:0], ["a"], 3, flat=True)
    with_nan = frame.copy()
    with_nan.loc[0, "a"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        ft.build_dataset(with_nan, ["a"], 3, flat=True)


# ---------------------------------------------------------------- sample_cut_points
def test_sample_cut_points_is_reproducible_and_seed_sensitive(train_df: pd.DataFrame) -> None:
    first = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=3)
    again = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=3)
    other = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=4)
    assert list(first.columns) == ["unit_id", "cycle"]
    assert first.equals(again)
    assert not first.equals(other)


def test_sample_cut_points_stay_in_bounds_and_leave_true_rul_of_at_least_one(train_df: pd.DataFrame) -> None:
    cuts = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=3)
    truth = dl.add_uncapped_rul(train_df)[["unit_id", "cycle", "rul_uncapped"]]
    joined = cuts.merge(truth, on=["unit_id", "cycle"], how="left")
    assert joined["rul_uncapped"].notna().all()  # every cut is a real (unit_id, cycle) row
    assert (joined["rul_uncapped"] >= 1).all()   # test engines are cut BEFORE failure
    assert (cuts["cycle"] >= 10).all()           # respects min_history


def test_sample_cut_points_are_distinct_and_capped_at_n_cuts(train_df: pd.DataFrame) -> None:
    cuts = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=3)
    assert not cuts.duplicated().any()
    assert (cuts.groupby("unit_id").size() == 5).all()  # synthetic engines are long enough for 5 cuts
    assert cuts["unit_id"].nunique() == train_df["unit_id"].nunique()


def test_an_engines_cuts_do_not_depend_on_which_other_engines_are_present(train_df: pd.DataFrame) -> None:
    everyone = ft.sample_cut_points(train_df, n_cuts=5, min_history=10, seed=3)
    two_engines = ft.sample_cut_points(train_df[train_df["unit_id"].isin([3, 7])], 5, 10, seed=3)
    expected = everyone[everyone["unit_id"].isin([3, 7])].reset_index(drop=True)
    assert two_engines.equals(expected)
    # Adding a brand-new engine must not move the existing engines' cuts either.
    extra = train_df[train_df["unit_id"] == 1].assign(unit_id=999)
    with_extra = ft.sample_cut_points(pd.concat([train_df, extra]), 5, 10, seed=3)
    assert with_extra[with_extra["unit_id"] != 999].reset_index(drop=True).equals(everyone)


def test_cut_generator_is_seeded_from_the_engine_id_as_well(train_df: pd.DataFrame) -> None:
    """Two identical engines with different ids must not get identical cut positions."""
    engine = train_df[train_df["unit_id"] == 1]
    twin = engine.assign(unit_id=2)
    cuts = ft.sample_cut_points(pd.concat([engine, twin]), n_cuts=5, min_history=10, seed=3)
    assert cuts[cuts["unit_id"] == 1]["cycle"].tolist() != cuts[cuts["unit_id"] == 2]["cycle"].tolist()


def test_sample_cut_points_for_very_short_engines() -> None:
    short = pd.DataFrame({"unit_id": [1, 2, 2, 3, 3, 3], "cycle": [1, 1, 2, 1, 2, 3]})
    cuts = ft.sample_cut_points(short, n_cuts=10, min_history=30, seed=0)
    # L=1: no valid cut. L=2: only cycle 1. L=3: range [min(30, 2), 2] = [2, 2], so only cycle 2.
    assert cuts.to_dict("records") == [{"unit_id": 2, "cycle": 1}, {"unit_id": 3, "cycle": 2}]
    assert ft.sample_cut_points(short[short["unit_id"] == 1], 3, 5, seed=0).empty


def test_sample_cut_points_rejects_non_positive_n_cuts(train_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="n_cuts"):
        ft.sample_cut_points(train_df, n_cuts=0, min_history=10, seed=0)


# ---------------------------------------------------------------- rows_at_cuts
def test_rows_at_cuts_is_an_inner_merge_that_keeps_the_left_order() -> None:
    pred = pd.DataFrame({"unit_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 2], "pred": [0.1, 0.2, 0.3, 0.4]})
    cuts = pd.DataFrame({"unit_id": [2, 1, 1, 9], "cycle": [2, 2, 2, 5]})  # duplicate and unknown rows
    result = ft.rows_at_cuts(pred, cuts)
    assert result.to_dict("records") == [
        {"unit_id": 1, "cycle": 2, "pred": 0.2},
        {"unit_id": 2, "cycle": 2, "pred": 0.4},
    ]


def test_rows_at_cuts_can_locate_rows_of_a_feature_matrix() -> None:
    frame = _tiny_frame()
    x, _, meta, _ = ft.build_dataset(frame, ["a", "b"], 3, flat=True)
    cuts = pd.DataFrame({"unit_id": [1, 2], "cycle": [4, 2]})
    positions = ft.rows_at_cuts(meta.assign(row=np.arange(len(meta))), cuts)["row"].to_numpy()
    assert positions.tolist() == [3, 6]  # engine 1 cycle 4 is row 3, engine 2 cycle 2 is row 6
    assert x[positions].shape == (2, 12)


# ---------------------------------------------------------------- truncation equivalence
@pytest.mark.parametrize("n_conditions", [1, 6])
def test_truncation_equivalence(make_raw_files, n_conditions: int) -> None:
    """The window at cut c built from the FULL engine equals the last window of the engine cut at c.

    This is what lets validation cut examples come from complete run-to-failure engines.
    """
    subset = "FD001" if n_conditions == 1 else "FD002"
    make_raw_files(subset, n_conditions=n_conditions)
    window = 8
    raw = dl.add_rul(dl.load_train(subset), cap=30)
    pre = Preprocessor(n_conditions, 1e-6, seed=0).fit(raw)
    cols = pre.selected_sensors_

    full_x, _, full_meta, _ = ft.build_dataset(pre.transform(raw), cols, window, flat=True)
    full_meta = full_meta.assign(row=np.arange(len(full_meta)))
    # min_history=2 lets some cuts fall before cycle `window`, so the padding path is covered too.
    cuts = ft.sample_cut_points(raw, n_cuts=6, min_history=2, seed=1)
    located = ft.rows_at_cuts(full_meta, cuts)
    assert len(located) == len(cuts) > 50
    assert (located["cycle"] < window).any()  # the short-history (padded) case is really exercised

    for unit_id, cycle, row in located[["unit_id", "cycle", "row"]].itertuples(index=False, name=None):
        truncated = raw[(raw["unit_id"] == unit_id) & (raw["cycle"] <= cycle)]
        x_last, _, meta_last, _ = ft.build_dataset(pre.transform(truncated), cols, window, flat=True, last_only=True)
        assert meta_last["cycle"].iloc[0] == cycle
        np.testing.assert_array_equal(x_last[0], full_x[row])


# ---------------------------------------------------------------- feature_set v2
def test_window_stats_v2_hand_computed_values() -> None:
    x_seq = np.array([[[1.0], [2.0], [4.0]]])  # window_size=3, one sensor
    flat, names = ft.window_stats(x_seq, ["s"], feature_set="v2")
    assert names == ["s_mean", "s_std", "s_min", "s_max", "s_last", "s_diff", "s_ewma", "s_last_minus_mean"]
    mean, std, low, high, last, diff, ewma, last_minus_mean = flat[0]
    assert mean == pytest.approx(7.0 / 3.0)
    assert std == pytest.approx(np.std([1.0, 2.0, 4.0]))
    assert (low, high, last) == (1.0, 4.0, 4.0)
    assert diff == pytest.approx(2.0)  # 4.0 - 2.0
    # window=3 -> alpha = 2/(3+1) = 0.5; weights = [0.25, 0.5, 1.0]/1.75 = [1/7, 2/7, 4/7]
    # ewma = 1*(1/7) + 2*(2/7) + 4*(4/7) = 21/7 = 3.0
    assert ewma == pytest.approx(3.0)
    assert last_minus_mean == pytest.approx(4.0 - 7.0 / 3.0)


def test_window_stats_v2_causal_changing_the_future_never_changes_the_past() -> None:
    frame = _tiny_frame()  # unit 1 has 5 cycles
    changed = frame.copy()
    changed.loc[(changed["unit_id"] == 1) & (changed["cycle"] == 4), "a"] = -999.0
    x_orig, meta_orig = ft.make_windows(frame, ["a", "b"], window_size=3)
    x_chg, meta_chg = ft.make_windows(changed, ["a", "b"], window_size=3)
    flat_orig, _ = ft.window_stats(x_orig, ["a", "b"], feature_set="v2")
    flat_chg, _ = ft.window_stats(x_chg, ["a", "b"], feature_set="v2")

    # Cycles 1-3 of engine 1 (rows 0, 1, 2) never see cycle 4
    np.testing.assert_array_equal(flat_orig[:3], flat_chg[:3])
    # Cycles 4 and 5 see the change
    assert not np.array_equal(flat_orig[3], flat_chg[3])
    assert not np.array_equal(flat_orig[4], flat_chg[4])
    # Engine 2 (rows 5, 6, 7) untouched
    np.testing.assert_array_equal(flat_orig[5:], flat_chg[5:])


def test_truncation_equivalence_v2(make_raw_files) -> None:
    make_raw_files("FD001", n_conditions=1)
    window = 8
    raw = dl.add_rul(dl.load_train("FD001"), cap=30)
    pre = Preprocessor(1, 1e-6, seed=0).fit(raw)
    cols = pre.selected_sensors_

    full_x, _, full_meta, _ = ft.build_dataset(pre.transform(raw), cols, window, flat=True, feature_set="v2")
    full_meta = full_meta.assign(row=np.arange(len(full_meta)))
    cuts = ft.sample_cut_points(raw, n_cuts=6, min_history=2, seed=1)
    located = ft.rows_at_cuts(full_meta, cuts)

    for unit_id, cycle, row in located[["unit_id", "cycle", "row"]].itertuples(index=False, name=None):
        truncated = raw[(raw["unit_id"] == unit_id) & (raw["cycle"] <= cycle)]
        x_last, _, meta_last, _ = ft.build_dataset(pre.transform(truncated), cols, window, flat=True, last_only=True, feature_set="v2")
        assert meta_last["cycle"].iloc[0] == cycle
        np.testing.assert_array_equal(x_last[0], full_x[row])


def test_window_stats_unknown_feature_set_raises() -> None:
    x_seq = np.zeros((2, 3, 2))
    with pytest.raises(ValueError, match="Unknown feature_set"):
        ft.window_stats(x_seq, ["s1", "s2"], feature_set="invalid")

