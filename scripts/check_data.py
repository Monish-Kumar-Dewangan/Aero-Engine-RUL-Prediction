"""Check that the NASA C-MAPSS files are in data/raw, and say how to get them if they are not.

The dataset is NOT downloaded automatically (download links move), so you place the files yourself.
This script only looks at the file PATHS: it never opens or reads a file, so it cannot touch the test data.
For each subset it needs three files:  train_FDxxx.txt, test_FDxxx.txt, RUL_FDxxx.txt.

Run from the project root:
    python scripts/check_data.py                  # the subset set in config.yaml
    python scripts/check_data.py --subset FD002   # one named subset
    python scripts/check_data.py --all            # all four subsets
Exit code: 0 = every file needed is present, 1 = something is missing, 2 = the configuration is invalid.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# `python scripts/check_data.py` puts the scripts/ folder (not the project root) on the import path,
# so add the project root once; then `from src import ...` works the same way as everywhere else.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402

FILE_PREFIXES = ("train", "test", "RUL")  # the three files of one subset, named <prefix>_<subset>.txt


def expected_files(subset: str) -> list[Path]:
    """The three paths the project reads for this subset (in config.RAW_DIR, read at call time)."""
    if subset not in config.VALID_SUBSETS:
        raise ValueError(f"subset must be one of {config.VALID_SUBSETS}, got {subset!r}")
    return [config.RAW_DIR / f"{prefix}_{subset}.txt" for prefix in FILE_PREFIXES]


def find_problems(subset: str) -> dict[Path, str]:
    """{path: reason} for every file that is not usable; an empty dict means all three files look present.

    Looks only at the paths and the file size (metadata): a missing file, a folder with the file's name,
    or an empty file (a failed download or copy) is a problem. No file is ever opened.
    """
    problems = {}
    for path in expected_files(subset):
        if not path.exists():
            problems[path] = "MISSING"
        elif not path.is_file():
            problems[path] = "NOT A FILE (it is a folder)"
        elif path.stat().st_size == 0:
            problems[path] = "EMPTY (a failed download or copy?)"
    return problems


def download_instructions(subset: str) -> str:
    """Manual steps to get the files. No link is hard-coded, because the download pages move."""
    names = ", ".join(path.name for path in expected_files(subset))
    return "\n".join([
        "The C-MAPSS files are not downloaded automatically (the download links move), so get them by hand:",
        '  1. Search the web for "NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set". It is published by the NASA',
        "     Prognostics Center of Excellence (Saxena and Goebel, 2008). Use the NASA page, or a copy you trust.",
        "  2. Unzip the download. It contains train_FD001.txt ... train_FD004.txt, test_FD00x.txt and RUL_FD00x.txt.",
        f"  3. For {subset} you need: {names}",
        f"  4. Copy those files directly into {config.RAW_DIR}  (not into a sub-folder, and keep the file names unchanged).",
        "  5. Run this check again: python scripts/check_data.py",
    ])


def check_subset(subset: str) -> bool:
    """Print the status of one subset (and the instructions if needed). True when every file is there."""
    print(f"Checking {subset} in {config.RAW_DIR}")
    problems = find_problems(subset)
    for path in expected_files(subset):
        print(f"  {problems.get(path, 'ok'):<8} {path.name}")
    if problems:
        print()
        print(download_instructions(subset))
    return not problems


def main(argv: list[str] | None = None) -> int:
    """Check one subset (default: the one in config.yaml) or all four. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Check that the C-MAPSS data files are in data/raw.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subset", choices=config.VALID_SUBSETS, help="subset to check (default: config.yaml)")
    group.add_argument("--all", action="store_true", help="check all four subsets")
    args = parser.parse_args(argv)

    if args.all:
        subsets = list(config.VALID_SUBSETS)
    elif args.subset:
        subsets = [args.subset]
    else:
        try:
            subsets = [config.load_config()["subset"]]
        except (FileNotFoundError, ValueError) as error:
            print(f"Cannot read config.yaml: {error}")
            return 2

    results = []
    for subset in subsets:
        results.append(check_subset(subset))
        print()
    if all(results):
        print("All files found. Next: python scripts/run_pipeline.py (or step by step: python -m src.train)")
        return 0
    print("Some files are missing: follow the steps above, then run this check again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
