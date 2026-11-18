"""Run the whole project in order: check_data -> train -> evaluate -> error_analysis -> visualize.

Each step is the same `main()` you can also run by hand (python -m src.train and so on). This script only calls them
one after another, stops at the first step that fails, and prints a summary with the time each step took.
make_samples is NOT part of the pipeline: it is a separate, optional command (python scripts/make_samples.py).

Run from the project root:
    python scripts/run_pipeline.py                       # everything, for the subset in config.yaml
    python scripts/run_pipeline.py --from evaluate       # resume at a step (for example after fixing a failure)
    python scripts/run_pipeline.py --from train --to train
Exit code: 0 = every requested step finished, 1 = a step failed (the message says which one and why).

About the test set: `evaluate` is the step that reads the official test files, and its numbers are only REPORTED.
If you change code, features or settings after looking at them, they become optimistic: write the change down in the
report section "Changes made after viewing test results".
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# `python scripts/run_pipeline.py` puts scripts/ (not the project root) on the import path: add the root once.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import check_data  # noqa: E402
from src import config, error_analysis, evaluate, train, visualize  # noqa: E402

logger = logging.getLogger(__name__)

PIPELINE_STEPS = ("check_data", "train", "evaluate", "error_analysis", "visualize")


def _step_functions() -> dict:
    """Step name -> the function to call. Built at call time, so each step uses the current module attribute."""
    return {"check_data": lambda: check_data.main([]),  # no arguments: checks the subset set in config.yaml
            "train": train.main, "evaluate": evaluate.main,
            "error_analysis": error_analysis.main, "visualize": visualize.main}


def _run_step(name: str):
    """Run one step. Returns None when it finished, or a short reason when it failed."""
    try:
        result = _step_functions()[name]()
    except SystemExit as stop:  # the step's own "stop with a message" (missing data, no trained models, ...)
        code = stop.code
        if code in (None, 0):
            return None
        return code if isinstance(code, str) else f"stopped with exit code {code}"
    if isinstance(result, int) and result != 0:  # check_data returns its exit code instead of exiting
        return f"stopped with exit code {result} (see the messages above)"
    return None


def run_pipeline(first: str = PIPELINE_STEPS[0], last: str = PIPELINE_STEPS[-1]) -> int:
    """Run the steps from `first` to `last` in order; stop at the first failure. Returns the exit code (0 or 1)."""
    for name in (first, last):
        if name not in PIPELINE_STEPS:
            raise ValueError(f"unknown step {name!r}; choose from {', '.join(PIPELINE_STEPS)}")
    start, stop_at = PIPELINE_STEPS.index(first), PIPELINE_STEPS.index(last)
    if start > stop_at:
        raise ValueError(f"--from {first} comes after --to {last}; the order is {' -> '.join(PIPELINE_STEPS)}")

    summary = []
    failure = None
    for name in PIPELINE_STEPS[start:stop_at + 1]:
        logger.info("######## step: %s ########", name)
        began = time.perf_counter()
        reason = _run_step(name)
        seconds = time.perf_counter() - began
        summary.append((name, "ok" if reason is None else "FAILED", seconds))
        if reason is not None:
            failure = (name, reason)
            break

    logger.info("Pipeline summary:\n%s", "\n".join(f"  {name:<15} {status:<7} {seconds:7.1f} s" for name, status, seconds in summary))
    if failure:
        name, reason = failure
        logger.error("Step '%s' failed: %s\nFix that, then resume with: python scripts/run_pipeline.py --from %s", name, reason, name)
        return 1

    ran = [name for name, _, _ in summary]
    if "evaluate" in ran:
        logger.info("Test results were REPORTED, not used to choose a model. If you now change code, features or settings, "
                    "record it in the report section 'Changes made after viewing test results'.")
    logger.info("Results are in %s (tables) and %s (figures); trained models are in %s.",
                config.METRICS_DIR, config.FIG_DIR, config.MODELS_DIR)
    logger.info("Next: streamlit run app/streamlit_app.py   (optional demo files: python scripts/make_samples.py)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the pipeline. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Run check_data -> train -> evaluate -> error_analysis -> visualize.")
    parser.add_argument("--from", dest="first", choices=PIPELINE_STEPS, default=PIPELINE_STEPS[0],
                        help="first step to run (default: check_data)")
    parser.add_argument("--to", dest="last", choices=PIPELINE_STEPS, default=PIPELINE_STEPS[-1],
                        help="last step to run (default: visualize)")
    args = parser.parse_args(argv)
    try:
        return run_pipeline(args.first, args.last)
    except ValueError as error:
        parser.error(str(error))  # prints the message and exits with code 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.exit(main())
