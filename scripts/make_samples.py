"""Demo CSV files for the Streamlit app, plus a manifest that says where each file came from.

Two sources (rule R4):
  --source synthetic  (default) Never reads any test file. It takes a TRAINING engine, adds a little Gaussian noise
                      (1.5% of each sensor's standard deviation), and truncates it at a random cut, so the file looks
                      like an engine that is still running. It is labelled "SYNTHETIC: interface demo only, not an
                      accuracy demonstration", and the manifest holds NO true RUL for it.
  --source test       Copies a few OFFICIAL test engines. Allowed only after evaluation is complete (every enabled model
                      has a test_predictions file), because looking at test engines is only safe once the test results
                      are final. The engines are picked at random, never by how well a model predicts them. The manifest
                      records their true RUL (uncapped and capped) so the app can show it, labelled "demo only".
This script writes no metrics. Nothing reads the manifest except the Streamlit display.

Run from the project root:
    python scripts/make_samples.py                          # 3 synthetic samples for the subset in config.yaml
    python scripts/make_samples.py --source test --n 2      # official test engines (after python -m src.evaluate)
Files go to app/sample_data/. Running a source again replaces that source's samples for that subset only.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# `python scripts/make_samples.py` puts scripts/ (not the project root) on the import path: add the root once.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, data_loader, evaluate, features  # noqa: E402

logger = logging.getLogger(__name__)

MANIFEST_NAME = "samples_manifest.json"
SYNTHETIC_NOTE = "SYNTHETIC: interface demo only, not an accuracy demonstration"
TEST_NOTE = "demo only"
DEFAULT_N = 3
DEFAULT_NOISE = 0.015  # noise standard deviation as a fraction of each sensor's standard deviation (1-2% in the brief)


def sample_dir() -> Path:
    """app/sample_data (computed from config.PROJECT_ROOT at call time, so tests can redirect it)."""
    return config.PROJECT_ROOT / "app" / "sample_data"


# ---------------------------------------------------------------- small helpers
def _check_n(n: int) -> None:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")


def _number(value: float):
    """12.0 becomes 12 (so the JSON reads 12), other values stay floats."""
    value = float(value)
    return int(value) if value.is_integer() else value


def _write_csv(engine: pd.DataFrame, name: str) -> None:
    """One engine as a comma-separated file with a header row: the 26 columns in file order."""
    folder = sample_dir()
    folder.mkdir(parents=True, exist_ok=True)
    engine[data_loader.ALL_COLS].to_csv(folder / name, index=False)


# ---------------------------------------------------------------- source 1: synthetic (never reads test data)
def make_synthetic_samples(subset: str, cfg: dict, n: int = DEFAULT_N, seed: int | None = None,
                           noise_fraction: float = DEFAULT_NOISE) -> list[dict]:
    """Write n synthetic demo engines (a noisy, truncated TRAINING engine each) and return their manifest entries.

    The cut is drawn by features.sample_cut_points, so the engine keeps at least min(cut_min_history, L-1) cycles
    and stops before failure. The manifest entries contain no true RUL: this is an interface demo.
    """
    _check_n(n)
    if noise_fraction < 0:
        raise ValueError(f"noise_fraction must be >= 0, got {noise_fraction!r}")
    seed = cfg["seed"] if seed is None else seed
    train = data_loader.load_train(subset)
    sensor_std = train[data_loader.SENSOR_COLS].std(ddof=0).to_numpy()  # one std per sensor, over the whole training set
    rng = np.random.default_rng(seed)

    entries = []
    for unit_id in rng.permutation(np.sort(train["unit_id"].unique())):
        if len(entries) == n:
            break
        engine = train[train["unit_id"] == unit_id]
        cut = features.sample_cut_points(engine, 1, cfg["cut_min_history"], seed)
        if cut.empty:  # an engine with a single cycle has no valid cut
            continue
        engine = engine[engine["cycle"] <= int(cut.loc[0, "cycle"])].copy()
        noise = rng.normal(0.0, 1.0, size=(len(engine), len(sensor_std))) * sensor_std * noise_fraction
        engine[data_loader.SENSOR_COLS] = (engine[data_loader.SENSOR_COLS].to_numpy() + noise).round(4)
        name = f"synthetic_{subset}_engine{int(unit_id)}.csv"
        _write_csv(engine, name)
        entries.append({"file": name, "source": "synthetic", "subset": subset, "unit_id": int(unit_id),
                        "n_cycles": int(len(engine)), "noise_fraction": noise_fraction, "seed": int(seed),
                        "derived_from": f"training engine {int(unit_id)} plus noise, cut before failure",
                        "note": SYNTHETIC_NOTE})
    if len(entries) < n:
        logger.warning("Only %d synthetic sample(s) could be made (asked for %d).", len(entries), n)
    return entries


# ---------------------------------------------------------------- source 2: official test engines (after evaluation)
def make_test_samples(subset: str, cfg: dict, n: int = DEFAULT_N, seed: int | None = None) -> list[dict]:
    """Write n official test engines (picked at random) and return their manifest entries with the true RUL.

    Raises RuntimeError, before reading any test file, unless evaluate.check_evaluation_complete is True.
    """
    _check_n(n)
    if not evaluate.check_evaluation_complete(subset, cfg):
        raise RuntimeError(
            "--source test is allowed only after EVERY enabled model has been evaluated on the test set (a "
            f"test_predictions_{subset}_<model>.csv file for each). Run `python -m src.evaluate` first, "
            "or use --source synthetic.")
    seed = cfg["seed"] if seed is None else seed
    test_df = data_loader.load_test(subset)
    truth = data_loader.align_test_rul(test_df, data_loader.load_test_rul(subset)).set_index("unit_id")["rul_true_uncapped"]
    ids = np.sort(truth.index.to_numpy())
    if n > len(ids):
        logger.warning("The test set has only %d engines; making %d samples instead of %d.", len(ids), len(ids), n)
    chosen = np.sort(np.random.default_rng(seed).permutation(ids)[:n])  # random: never chosen by prediction quality

    entries = []
    for unit_id in chosen:
        engine = test_df[test_df["unit_id"] == unit_id]
        uncapped = float(truth.loc[unit_id])
        name = f"official_test_{subset}_engine{int(unit_id)}.csv"
        _write_csv(engine, name)
        entries.append({"file": name, "source": "official_test", "subset": subset, "unit_id": int(unit_id),
                        "n_cycles": int(len(engine)), "rul_true_uncapped": _number(uncapped),
                        "rul_true_capped": _number(min(uncapped, cfg["rul_cap"])), "rul_cap": _number(cfg["rul_cap"]),
                        "note": TEST_NOTE})
    return entries


# ---------------------------------------------------------------- the manifest
def _read_manifest(path: Path) -> list[dict]:
    """The sample entries of an existing manifest ([] if there is none, or it cannot be read)."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        samples = data["samples"]
        if not isinstance(samples, list) or not all(isinstance(entry, dict) for entry in samples):
            raise ValueError("'samples' must be a list of objects")
        return samples
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        logger.warning("%s could not be read (%s); starting a new manifest.", path.name, error)
        return []


def update_manifest(entries: list[dict], source: str, subset: str) -> Path:
    """Replace this source's entries for this subset (other sources and subsets are kept) and write the manifest.

    The CSV files of replaced entries that are no longer listed are deleted, so no orphan files pile up.
    """
    folder = sample_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MANIFEST_NAME
    old = _read_manifest(path)

    def replaced(entry: dict) -> bool:
        return entry.get("source") == source and entry.get("subset") == subset

    still_listed = {entry["file"] for entry in entries}
    for entry in filter(replaced, old):
        name = Path(str(entry.get("file", ""))).name  # a bare file name only: never delete outside the folder
        if name and name not in still_listed:
            (folder / name).unlink(missing_ok=True)
    manifest = {"samples": [entry for entry in old if not replaced(entry)] + entries}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> None:
    """Make the demo samples for the chosen source and write the manifest."""
    parser = argparse.ArgumentParser(description="Make demo CSV files and a manifest for the Streamlit app.")
    parser.add_argument("--source", choices=("synthetic", "test"), default="synthetic",
                        help="synthetic (default, never touches test data) or test (only after evaluation)")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help=f"number of samples (default {DEFAULT_N})")
    parser.add_argument("--subset", choices=config.VALID_SUBSETS, help="subset (default: config.yaml)")
    parser.add_argument("--seed", type=int, help="random seed (default: config.yaml)")
    args = parser.parse_args(argv)

    try:
        cfg = config.load_config()
        subset = args.subset or cfg["subset"]
        if args.source == "synthetic":
            entries = make_synthetic_samples(subset, cfg, args.n, args.seed)
            source = "synthetic"
        else:
            entries = make_test_samples(subset, cfg, args.n, args.seed)
            source = "official_test"
        if not entries:
            raise ValueError(f"No {source} samples could be made for {subset}.")
        manifest = update_manifest(entries, source, subset)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error

    logger.info("Wrote %d %s sample(s) for %s to %s and listed them in %s.", len(entries), source, subset,
                sample_dir(), manifest.name)
    if source == "synthetic":
        logger.info("%s. The manifest holds no true RUL for these files.", SYNTHETIC_NOTE)
    else:
        logger.info("These are OFFICIAL test engines, picked at random. The true RUL in the manifest is for display only (%s). "
                    "Never use these engines for training, tuning or model choice.", TEST_NOTE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
