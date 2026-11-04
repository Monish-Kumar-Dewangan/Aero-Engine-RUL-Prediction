"""Shared pytest fixtures: synthetic C-MAPSS-like data written in the REAL file format.

No test ever needs the real dataset. Every test also gets its output folders
redirected to a temporary directory, so nothing is written into your project.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, data_loader

# Which synthetic sensors do what (21 in total):
#   degrading: drift with engine wear (carry the signal)
#   noise:     random only (carry no signal)
#   constant:  never change within one operating condition (must be dropped by the Preprocessor)
DEGRADING_SENSORS = [f"sensor_{i}" for i in (2, 3, 4, 7, 11, 12, 15, 20)]
NOISE_SENSORS = [f"sensor_{i}" for i in (6, 8, 9, 10, 13, 14, 17, 21)]
CONSTANT_SENSORS = [f"sensor_{i}" for i in (1, 5, 16, 18, 19)]

# Operating points (setting_1, setting_2, setting_3). Row 0 is the single-condition case.
CONDITION_CENTERS = np.array(
    [[0.0, 0.0, 100.0], [10.0, 0.25, 100.0], [20.0, 0.7, 100.0],
     [25.0, 0.62, 60.0], [35.0, 0.84, 100.0], [42.0, 0.84, 100.0]]
)


# ---------------------------------------------------------------- synthetic data
def _make_engine(rng: np.random.Generator, unit_id: int, length: int, n_conditions: int) -> pd.DataFrame:
    """Build one complete run-to-failure engine with `length` cycles (26 columns)."""
    cycles = np.arange(1, length + 1)
    wear = (cycles / length) ** 2  # 0 -> 1, accelerating towards failure
    cond = rng.integers(0, n_conditions, size=length) if n_conditions > 1 else np.zeros(length, dtype=int)
    settings = CONDITION_CENTERS[cond] + rng.normal(0.0, 0.01, size=(length, 3))
    engine_shift = rng.normal(0.0, 0.3, size=21)  # each engine starts slightly different

    sensors = np.empty((length, 21))
    for k in range(1, 22):
        name = f"sensor_{k}"
        column = 50.0 + 5.0 * k + 20.0 * cond * (1 + k % 3)  # operating condition shifts the level
        if name in DEGRADING_SENSORS:
            sign = 1.0 if k % 2 == 0 else -1.0
            column = column + engine_shift[k - 1] + sign * 3.0 * wear + rng.normal(0.0, 0.2, size=length)
        elif name in NOISE_SENSORS:
            column = column + engine_shift[k - 1] + rng.normal(0.0, 0.5, size=length)
        sensors[:, k - 1] = column

    values = np.column_stack([np.full(length, unit_id), cycles, settings, sensors])
    return pd.DataFrame(values, columns=data_loader.ALL_COLS)


def _write_table(path: Path, frame: pd.DataFrame) -> None:
    """Write a frame like the real files: space-separated, no header, trailing space."""
    with path.open("w", encoding="utf-8") as handle:
        for row in frame.itertuples(index=False):
            numbers = " ".join(f"{value:.4f}" for value in row[2:])
            handle.write(f"{int(row[0])} {int(row[1])} {numbers} \n")


# ---------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _redirect_output_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every project folder at tmp_path for every test (works because modules read config.X)."""
    for name in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIG_DIR", "METRICS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, folder)


@pytest.fixture()
def small_cfg() -> dict:
    """The real config.yaml, shrunk so that tests run in seconds on tiny synthetic data."""
    cfg = config.load_config()
    cfg.update(subset="FD001", rul_cap=30, window_size=8, val_fraction=0.25, cv_folds=3,
               cuts_per_engine=3, val_cuts_per_engine=5, cut_min_history=5)
    cfg["random_forest"].update(n_estimators=10, max_depth=5, min_samples_leaf=2, n_jobs=1)
    cfg["xgboost"].update(n_estimators=40, learning_rate=0.3, max_depth=3, early_stopping_rounds=5)
    cfg["tuning"]["enabled"] = False
    cfg["deep"]["enabled"] = False
    config.validate_config(cfg)
    return cfg


@pytest.fixture()
def make_raw_files():
    """Factory: write train/test/RUL files for a subset into config.RAW_DIR and describe them.

    Test engine 1 is cut after only 5 cycles (shorter than the window, true RUL above the
    cap) and test engine 2 is cut one cycle before failure (true RUL = 1): fixed edge cases.
    """
    def _make(subset: str = "FD001", n_train: int = 20, n_test: int = 6, seed: int = 0,
              n_conditions: int = 1) -> dict:
        rng = np.random.default_rng(seed)
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)

        train_frames, train_lengths = [], {}
        for unit_id in range(1, n_train + 1):
            length = int(rng.integers(45, 80))
            train_lengths[unit_id] = length
            train_frames.append(_make_engine(rng, unit_id, length, n_conditions))
        _write_table(config.RAW_DIR / f"train_{subset}.txt", pd.concat(train_frames, ignore_index=True))

        test_frames, test_rul = [], []
        for unit_id in range(1, n_test + 1):
            length = int(rng.integers(45, 80))
            full = _make_engine(rng, unit_id, length, n_conditions)
            cut = 5 if unit_id == 1 else length - 1 if unit_id == 2 else int(rng.integers(10, length))
            test_frames.append(full.iloc[:cut])
            test_rul.append(length - cut)
        _write_table(config.RAW_DIR / f"test_{subset}.txt", pd.concat(test_frames, ignore_index=True))
        (config.RAW_DIR / f"RUL_{subset}.txt").write_text("".join(f"{v}\n" for v in test_rul), encoding="utf-8")

        return {
            "subset": subset, "n_train": n_train, "n_test": n_test, "n_conditions": n_conditions,
            "train_lengths": train_lengths, "test_rul": np.array(test_rul, dtype=float),
            "constant_sensors": CONSTANT_SENSORS, "degrading_sensors": DEGRADING_SENSORS,
            "noise_sensors": NOISE_SENSORS, "condition_centers": CONDITION_CENTERS[:n_conditions],
        }
    return _make


@pytest.fixture()
def raw_files(make_raw_files) -> dict:
    """Default synthetic FD001-style files (20 train engines, 6 test engines) already written."""
    return make_raw_files()


@pytest.fixture()
def train_df(raw_files: dict) -> pd.DataFrame:
    """The synthetic training table, loaded through the real data_loader.load_train."""
    return data_loader.load_train(raw_files["subset"])
