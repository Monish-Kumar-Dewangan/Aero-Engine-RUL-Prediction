"""Label-shuffle sanity check: can the pipeline learn from labels that carry NO information?

Idea: train the same model twice on the same training windows. Once with the true RUL labels, once with the labels
randomly permuted across windows (so features and labels no longer belong together). Score both on held-out
engines, and compare with a constant baseline that always predicts the training-label mean.

    real labels      -> should beat the baseline clearly (the features do carry signal)
    shuffled labels  -> should NOT beat the baseline (there is nothing to learn)
If shuffled labels still give a good score, something leaks the answer into the features or the evaluation.

It uses only the official TRAINING files, split by engine (the same seeded split as the project). It never reads
test data and writes nothing. The thresholds below are rules of thumb, not statistics: read the numbers as well.

Run from the project root:
    python scripts/label_shuffle_check.py                       # subset from config.yaml, model ridge
    python scripts/label_shuffle_check.py --model random_forest --shuffles 5
Exit code: 0 = both expectations hold, 1 = one failed (investigate), 2 = the data files are missing.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# `python scripts/label_shuffle_check.py` puts scripts/ (not the project root) on the import path: add the root once.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src import config, data_loader, features, metrics, models  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)

REAL_MUST_BE_BELOW = 0.90      # real-label RMSE must be under 90% of the baseline RMSE
SHUFFLED_MUST_BE_ABOVE = 0.95  # shuffled-label RMSE must stay at or above 95% of the baseline RMSE
DEFAULT_SHUFFLES = 3


def _fit_and_score(model_name: str, cfg: dict, x_fit: np.ndarray, y_fit: np.ndarray,
                   x_hold: np.ndarray, y_hold: np.ndarray) -> float:
    """Fit one fresh model on (x_fit, y_fit) and return its RMSE on the held-out windows (predictions clipped)."""
    model = models.get_model(model_name, cfg)
    models.fit_model(model, x_fit, y_fit)
    prediction = np.clip(model.predict(x_hold), 0.0, cfg["rul_cap"])
    return metrics.rmse(y_hold, prediction)


def run_check(subset: str, cfg: dict, model_name: str = "ridge", n_shuffles: int = DEFAULT_SHUFFLES,
              seed: int | None = None) -> dict:
    """Run the check and return the numbers and the two verdicts (see the module docstring)."""
    if n_shuffles < 1:
        raise ValueError(f"n_shuffles must be >= 1, got {n_shuffles!r}")
    if model_name not in config.enabled_models(cfg):
        raise ValueError(f"model {model_name!r} is not one of the enabled models {config.enabled_models(cfg)}")
    if model_name.startswith("deep_"):
        raise ValueError("this check supports the flat-feature models (ridge, random_forest, xgboost) only")
    seed = cfg["seed"] if seed is None else seed

    train = data_loader.load_train(subset)
    fit_ids, hold_ids = data_loader.split_engines(train["unit_id"].unique(), cfg["val_fraction"], seed)
    fit_df = data_loader.add_rul(train[train["unit_id"].isin(fit_ids)], cfg["rul_cap"])
    hold_df = data_loader.add_rul(train[train["unit_id"].isin(hold_ids)], cfg["rul_cap"])

    pre = Preprocessor(cfg["condition_clusters"][subset], cfg["constant_std_threshold"], cfg["seed"]).fit(fit_df)
    cols, window = pre.selected_sensors_, cfg["window_size"]
    x_fit, y_fit, _, _ = features.build_dataset(pre.transform(fit_df), cols, window, flat=True)
    x_hold, y_hold, _, _ = features.build_dataset(pre.transform(hold_df), cols, window, flat=True)

    baseline = metrics.rmse(y_hold, np.full(len(y_hold), float(np.mean(y_fit))))
    real = _fit_and_score(model_name, cfg, x_fit, y_fit, x_hold, y_hold)
    rng = np.random.default_rng(seed)
    shuffled = [_fit_and_score(model_name, cfg, x_fit, rng.permutation(y_fit), x_hold, y_hold)
                for _ in range(n_shuffles)]
    shuffled_mean = float(np.mean(shuffled))

    real_ratio, shuffled_ratio = real / baseline, shuffled_mean / baseline
    return {"subset": subset, "model": model_name, "n_shuffles": n_shuffles,
            "n_fit_engines": int(len(fit_ids)), "n_hold_engines": int(len(hold_ids)),
            "baseline_rmse": baseline, "real_rmse": real, "shuffled_rmse_mean": shuffled_mean,
            "real_over_baseline": real_ratio, "shuffled_over_baseline": shuffled_ratio,
            "real_learns": bool(real_ratio < REAL_MUST_BE_BELOW),
            "shuffled_fails_to_learn": bool(shuffled_ratio >= SHUFFLED_MUST_BE_ABOVE)}


def main(argv: list[str] | None = None) -> int:
    """Command line. Returns the exit code (0 both expectations hold, 1 one failed, 2 data missing)."""
    parser = argparse.ArgumentParser(description="Label-shuffle sanity check on the training engines.")
    parser.add_argument("--subset", choices=config.VALID_SUBSETS, help="subset (default: config.yaml)")
    parser.add_argument("--model", default="ridge", help="ridge, random_forest or xgboost (default ridge)")
    parser.add_argument("--shuffles", type=int, default=DEFAULT_SHUFFLES, help=f"permutations (default {DEFAULT_SHUFFLES})")
    args = parser.parse_args(argv)
    cfg = config.load_config()
    subset = args.subset or cfg["subset"]
    try:
        result = run_check(subset, cfg, args.model, args.shuffles)
    except FileNotFoundError as error:
        logger.error("%s\nRun `python scripts/check_data.py` for what is missing.", error)
        return 2
    except ValueError as error:
        parser.error(str(error))  # prints the message and exits with code 2

    logger.info("Label-shuffle check: %s, %s, fitted on %d engines, scored on %d held-out engines.",
                result["subset"], result["model"], result["n_fit_engines"], result["n_hold_engines"])
    logger.info("  constant-mean baseline RMSE : %.2f", result["baseline_rmse"])
    logger.info("  real labels RMSE            : %.2f  (%.2f x baseline; expected below %.2f)",
                result["real_rmse"], result["real_over_baseline"], REAL_MUST_BE_BELOW)
    logger.info("  shuffled labels RMSE (mean of %d): %.2f  (%.2f x baseline; expected at or above %.2f)",
                result["n_shuffles"], result["shuffled_rmse_mean"], result["shuffled_over_baseline"], SHUFFLED_MUST_BE_ABOVE)
    if result["real_learns"] and result["shuffled_fails_to_learn"]:
        logger.info("OK: the model learns from real labels and cannot learn from shuffled ones.")
        return 0
    if not result["real_learns"]:
        logger.error("The model barely beats the constant baseline on real labels: check features, cap and window.")
    if not result["shuffled_fails_to_learn"]:
        logger.error("Shuffled labels still score well: look for leakage into the features or the evaluation.")
    return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
