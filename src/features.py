"""Sliding-window features, simulated test-style cut points, and the ONE dataset builder.

Windows are CAUSAL: the window for cycle t holds only cycles <= t of that engine.
Together with the row-wise Preprocessor this gives "truncation equivalence": the window
at cut cycle c built from an engine's FULL history equals the last window of the same
engine truncated at c. That is why validation cut examples can come from complete engines.

build_dataset is the single path used by training, evaluation and prediction, so the
three cannot drift apart. This is a library module (no command-line entry point).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

STAT_NAMES_V1 = ("mean", "std", "min", "max", "slope", "last")
STAT_NAMES_V2 = ("mean", "std", "min", "max", "last", "diff", "ewma", "last_minus_mean")
STAT_NAMES = STAT_NAMES_V1
_FORBIDDEN_FEATURES = ("unit_id", "cycle", "rul")  # identifiers and labels are never features


# ---------------------------------------------------------------- windows
def _check_window_inputs(df: pd.DataFrame, feature_cols: list[str], window_size: int) -> None:
    """Validate the arguments shared by the window builders; raise ValueError with a clear message."""
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size!r}")
    if not feature_cols:
        raise ValueError("feature_cols is empty.")
    missing = [c for c in ["unit_id", "cycle"] + list(feature_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required column(s): {', '.join(missing)}")
    if len(df) == 0:
        raise ValueError("Cannot build windows from an empty DataFrame.")
    if df[list(feature_cols)].isna().any().any():
        raise ValueError("Feature columns contain missing values.")


def _build_windows(df: pd.DataFrame, feature_cols: list[str], window_size: int,
                   last_only: bool) -> tuple[np.ndarray, pd.DataFrame]:
    """Shared implementation: causal, front-padded windows plus a meta frame in the same order."""
    _check_window_inputs(df, feature_cols, window_size)
    ordered = df.sort_values(["unit_id", "cycle"], kind="stable").reset_index(drop=True)
    meta_cols = ["unit_id", "cycle"] + (["rul"] if "rul" in ordered.columns else [])

    blocks, metas = [], []
    for _, engine in ordered.groupby("unit_id", sort=True):
        values = engine[list(feature_cols)].to_numpy(dtype=float)
        # Edge-pad at the START by repeating the engine's first row, so window i always ends at row i.
        padded = np.concatenate([np.repeat(values[:1], window_size - 1, axis=0), values], axis=0)
        if last_only:
            blocks.append(padded[-window_size:][None, :, :])
            metas.append(engine[meta_cols].iloc[[-1]])
        else:
            windows = sliding_window_view(padded, window_size, axis=0)  # (n_rows, n_features, window)
            blocks.append(windows.transpose(0, 2, 1))                   # (n_rows, window, n_features)
            metas.append(engine[meta_cols])
    return np.concatenate(blocks, axis=0), pd.concat(metas, ignore_index=True)


def make_windows(df: pd.DataFrame, feature_cols: list[str], window_size: int) -> tuple[np.ndarray, pd.DataFrame]:
    """One causal window per cycle per engine.

    Returns (X_seq [n_windows, window_size, n_features], meta DataFrame[unit_id, cycle, rul if present]),
    ordered by unit_id then cycle. Does not mutate df.
    """
    return _build_windows(df, feature_cols, window_size, last_only=False)


def last_window_per_engine(df: pd.DataFrame, feature_cols: list[str],
                           window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Only the final window of each engine: (X_seq [n_engines, window, n_features], unit_ids ascending)."""
    x_seq, meta = _build_windows(df, feature_cols, window_size, last_only=True)
    return x_seq, meta["unit_id"].to_numpy()


def window_stats(x_seq: np.ndarray, feature_cols: list[str],
                 feature_set: str = "v1") -> tuple[np.ndarray, list[str]]:
    """Summarise each window per sensor.

    For feature_set="v1": mean, std, min, max, slope, last value (6 * n_features).
    For feature_set="v2": mean, std, min, max, last, first-difference, EWMA, last-minus-mean (8 * n_features).
    Returns (X_flat, names), sensor by sensor.
    """
    if x_seq.ndim != 3 or x_seq.shape[2] != len(feature_cols):
        raise ValueError(f"x_seq must have shape (n, window, {len(feature_cols)}), got {x_seq.shape}")
    window = x_seq.shape[1]

    if feature_set == "v1":
        t_centred = np.arange(window) - (window - 1) / 2.0                   # time steps, mean removed
        slope = (x_seq * t_centred[None, :, None]).sum(axis=1) / (t_centred ** 2).sum()
        stats = np.stack([x_seq.mean(axis=1), x_seq.std(axis=1), x_seq.min(axis=1),
                          x_seq.max(axis=1), slope, x_seq[:, -1, :]], axis=2)  # (n, n_features, 6)
        names = [f"{col}_{stat}" for col in feature_cols for stat in STAT_NAMES_V1]
        return stats.reshape(len(x_seq), -1), names
    elif feature_set == "v2":
        mean = x_seq.mean(axis=1)
        std = x_seq.std(axis=1)
        minimum = x_seq.min(axis=1)
        maximum = x_seq.max(axis=1)
        last = x_seq[:, -1, :]
        diff = x_seq[:, -1, :] - x_seq[:, -2, :]

        # Normalized exponential weights ending at cycle t (last index in window)
        alpha = 2.0 / (window + 1.0)
        weights = (1.0 - alpha) ** np.arange(window - 1, -1, -1, dtype=float)
        weights /= weights.sum()
        ewma = (x_seq * weights[None, :, None]).sum(axis=1)

        last_minus_mean = last - mean
        stats = np.stack([mean, std, minimum, maximum, last, diff, ewma, last_minus_mean], axis=2)  # (n, n_features, 8)
        names = [f"{col}_{stat}" for col in feature_cols for stat in STAT_NAMES_V2]
        return stats.reshape(len(x_seq), -1), names
    else:
        raise ValueError(f"Unknown feature_set {feature_set!r}; must be 'v1' or 'v2'.")


def build_dataset(df_pre: pd.DataFrame, feature_cols: list[str], window_size: int, flat: bool,
                  last_only: bool = False, feature_set: str = "v1") -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame, list[str]]:
    """The single path from a preprocessed frame to model inputs.

    Returns (X, y_or_None, meta, feature_names). X is flat (6 * n_features for v1, 8 * n_features for v2)
    when flat, otherwise [n, window, n_features]. y is the 'rul' column when present. With last_only, one row per engine.
    """
    forbidden = [c for c in feature_cols if c in _FORBIDDEN_FEATURES]
    if forbidden:  # a real check, not `assert`, so it survives `python -O`
        raise ValueError(f"feature_cols must not contain {forbidden}: identifiers and labels are never features.")
    x_seq, meta = _build_windows(df_pre, list(feature_cols), window_size, last_only)
    y = meta["rul"].to_numpy(dtype=float) if "rul" in meta.columns else None
    if flat:
        x, names = window_stats(x_seq, list(feature_cols), feature_set=feature_set)
    else:
        x, names = x_seq, list(feature_cols)
    return x, y, meta, names


# ---------------------------------------------------------------- simulated test cut points
def sample_cut_points(df: pd.DataFrame, n_cuts: int, min_history: int, seed: int) -> pd.DataFrame:
    """Simulate test-style truncation on COMPLETE run-to-failure engines (never test engines).

    For an engine whose last cycle is L, draw up to n_cuts DISTINCT cut cycles uniformly from
    [min(min_history, L-1), L-1], so the true RUL at every cut is >= 1. An engine with L = 1 has no
    valid cut and yields none. Each engine uses its own generator seeded from (seed, unit_id), so
    its cuts do not depend on which other engines are in df.
    Assumption: official test truncation points are roughly uniform; their real distribution is unknown.
    """
    if n_cuts < 1:
        raise ValueError(f"n_cuts must be >= 1, got {n_cuts!r}")
    rows: list[tuple[int, int]] = []
    for unit_id, cycles in df.groupby("unit_id")["cycle"]:
        cycles = np.sort(cycles.to_numpy())
        last = int(cycles[-1])
        low = max(1, min(min_history, last - 1))
        candidates = cycles[(cycles >= low) & (cycles <= last - 1)]
        if len(candidates) == 0:
            continue
        rng = np.random.default_rng([seed, int(unit_id)])
        chosen = rng.choice(candidates, size=min(n_cuts, len(candidates)), replace=False)
        rows.extend((int(unit_id), int(c)) for c in np.sort(chosen))
    return pd.DataFrame(rows, columns=["unit_id", "cycle"]).astype("int64")


def rows_at_cuts(pred_df: pd.DataFrame, cuts: pd.DataFrame) -> pd.DataFrame:
    """Keep only the rows of pred_df whose (unit_id, cycle) is a cut point (inner merge, left order kept).

    To find the matching rows of a feature matrix, add a positional column first, e.g.
    rows_at_cuts(meta.assign(row=np.arange(len(meta))), cuts)["row"].
    """
    return pred_df.merge(cuts[["unit_id", "cycle"]].drop_duplicates(), on=["unit_id", "cycle"], how="inner")
