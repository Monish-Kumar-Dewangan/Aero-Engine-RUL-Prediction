"""Load NASA C-MAPSS files, build RUL labels, split engines, align test truth.

Paths are read as `config.RAW_DIR` at call time (never imported by name), so the
tests can redirect them to a temporary folder.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = ["unit_id", "cycle"] + SETTING_COLS + SENSOR_COLS  # 26 columns, file order

_DTYPES = {"unit_id": "int64", "cycle": "int64", **{c: "float64" for c in SETTING_COLS + SENSOR_COLS}}


# ---------------------------------------------------------------- reading files
def _raw_path(prefix: str, subset: str) -> Path:
    """Return RAW_DIR/<prefix>_<subset>.txt, or raise a FileNotFoundError that says what to do."""
    if subset not in config.VALID_SUBSETS:
        raise ValueError(f"subset must be one of {config.VALID_SUBSETS}, got {subset!r}")
    path = config.RAW_DIR / f"{prefix}_{subset}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}\n"
            f"The C-MAPSS files are not downloaded automatically. Place train_{subset}.txt, "
            f"test_{subset}.txt and RUL_{subset}.txt in {config.RAW_DIR}.\n"
            "Run `python scripts/check_data.py` for download instructions."
        )
    return path


def _read_engine_file(prefix: str, subset: str) -> pd.DataFrame:
    """Read a 26-column C-MAPSS table (train or test) into a clean, sorted DataFrame."""
    path = _raw_path(prefix, subset)
    # sep=r"\s+" treats any run of spaces as one separator and ignores trailing spaces.
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(ALL_COLS):
        raise ValueError(f"{path.name} has {frame.shape[1]} columns, expected {len(ALL_COLS)}.")
    frame.columns = ALL_COLS
    if frame.isna().any().any():
        raise ValueError(f"{path.name} contains missing values.")
    frame = frame.astype(_DTYPES).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    if frame.duplicated(["unit_id", "cycle"]).any():
        raise ValueError(f"{path.name} has duplicate (unit_id, cycle) rows.")
    return frame


def load_train(subset: str) -> pd.DataFrame:
    """Load train_<subset>.txt: complete run-to-failure trajectories, one row per engine cycle."""
    return _read_engine_file("train", subset)


def load_test(subset: str) -> pd.DataFrame:
    """Load test_<subset>.txt: engine histories that are cut off BEFORE failure.

    Only evaluate.py and scripts/make_samples.py may call this (rule R4).
    """
    return _read_engine_file("test", subset)


def load_test_rul(subset: str) -> np.ndarray:
    """Load RUL_<subset>.txt: the true remaining cycles at the end of each test engine.

    Row i belongs to the i-th test engine in ascending unit_id order (see align_test_rul).
    """
    path = _raw_path("RUL", subset)
    values = pd.read_csv(path, sep=r"\s+", header=None)
    if values.shape[1] != 1 or values.isna().any().any():
        raise ValueError(f"{path.name} must contain exactly one numeric column with no gaps.")
    return values.iloc[:, 0].to_numpy(dtype=float)


# ---------------------------------------------------------------- labels
def _cycles_to_failure(df: pd.DataFrame) -> pd.Series:
    """Per row: (last cycle of that engine) - (this cycle). Needs the COMPLETE trajectory."""
    return df.groupby("unit_id")["cycle"].transform("max") - df["cycle"]


def add_rul(df: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Return a copy of df with column 'rul' = min(last_cycle - cycle, cap).

    WHY cap (rule R1): early-life degradation is invisible in the sensors, so uncapped
    labels hurt accuracy. Trade-off: the model can never predict above `cap`.
    Valid ONLY for complete run-to-failure engines (training data and its splits).
    Test engines are truncated, so their RUL must come from align_test_rul instead.
    """
    if cap <= 0:
        raise ValueError(f"cap must be > 0, got {cap!r}")
    out = df.copy()
    out["rul"] = _cycles_to_failure(out).clip(upper=cap).astype(float)
    return out


def add_uncapped_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with column 'rul_uncapped' = last_cycle - cycle (no cap).

    Same restriction as add_rul: complete run-to-failure engines only, never test engines.
    """
    out = df.copy()
    out["rul_uncapped"] = _cycles_to_failure(out).astype(float)
    return out


# ---------------------------------------------------------------- splitting
def split_engines(unit_ids, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split engine IDs (never rows) into (cv_pool_ids, val_pool_ids): disjoint, seeded, sorted."""
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be strictly between 0 and 1, got {val_fraction!r}")
    ids = np.unique(np.asarray(unit_ids))  # sorted and de-duplicated, so the result is repeatable
    if len(ids) < 2:
        raise ValueError(f"Need at least 2 engines to make two pools, got {len(ids)}.")
    n_val = int(round(val_fraction * len(ids)))
    n_val = min(max(n_val, 1), len(ids) - 1)  # both pools must be non-empty
    shuffled = np.random.default_rng(seed).permutation(ids)
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])


# ---------------------------------------------------------------- test truth
def align_test_rul(test_df: pd.DataFrame, rul_array: np.ndarray) -> pd.DataFrame:
    """Pair each test engine with its true RUL from the RUL file.

    Row i of the RUL file belongs to the i-th engine in ascending unit_id order.
    Returns DataFrame[unit_id, rul_true_uncapped]. Never infer test RUL from the
    test engine's last observed cycle: test engines are truncated before failure.
    """
    engine_ids = np.sort(test_df["unit_id"].unique())
    values = np.asarray(rul_array, dtype=float).ravel()
    if len(engine_ids) != len(values):
        raise ValueError(
            f"Test file has {len(engine_ids)} engines but the RUL file has {len(values)} rows; "
            "they must match. Check that both files belong to the same subset."
        )
    return pd.DataFrame({"unit_id": engine_ids, "rul_true_uncapped": values})


def main() -> None:
    """Print a summary of the TRAINING data for the configured subset (never opens test files)."""
    cfg = config.load_config()
    subset = cfg["subset"]
    try:
        train = load_train(subset)
    except FileNotFoundError as error:  # a clear message and a non-zero exit code, not a traceback
        raise SystemExit(str(error)) from error
    lengths = train.groupby("unit_id")["cycle"].max()
    cv_ids, val_ids = split_engines(train["unit_id"].unique(), cfg["val_fraction"], cfg["seed"])
    logger.info("%s train: %d rows, %d engines", subset, len(train), len(lengths))
    logger.info("Engine lifetime (cycles): min=%d, median=%d, max=%d", lengths.min(), lengths.median(), lengths.max())
    logger.info("cv_pool=%d engines, val_pool=%d engines", len(cv_ids), len(val_ids))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
