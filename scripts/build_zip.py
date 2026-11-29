"""Build Aero_Engine_RUL_Prediction_FINAL.zip reproducibly: the same files always give the same bytes (same SHA-256).

What makes it reproducible: entries are sorted by name, every entry gets the same fixed timestamp and the same fixed
file permissions, paths use forward slashes, the compression level is fixed, no directory entries are written, and the
zip never includes itself.

What goes in is decided by an ALLOW-LIST, not by "everything except": only the files named in ROOT_FILES, the
.gitkeep placeholders, the files with an allowed extension inside SOURCE_DIRS, docs/*.md, screenshots, small
result tables in reports/extra and reports/metrics (excluding large oof_window/val_window CSVs), synthetic
app/sample_data demos, and small non-Random-Forest model artifacts (.joblib except random_forest.joblib). Raw data
files, large random_forest weights, caches and virtual environments never slip in.

Run from the project root:
    python scripts/build_zip.py                 # writes Aero_Engine_RUL_Prediction_FINAL.zip in the project root
    python scripts/build_zip.py --list          # only print the files that would be shipped
    python scripts/build_zip.py --output some.zip
Exit code: 0 = built (or listed), 1 = a required file is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOP_FOLDER = "aero-engine-rul"
DEFAULT_ZIP_NAME = "Aero_Engine_RUL_Prediction_FINAL.zip"

ROOT_FILES = (
    "config.yaml",
    "config_v2.yaml",
    "requirements.txt",
    "requirements.lock.txt",
    "pytest.ini",
    ".gitignore",
    "README.md",
    "DATASET_SETUP.md",
    "run_dashboard.bat",
    "docs/README.md",
    "docs/REPORT_OUTLINE.md",
    "docs/audit/PROJECT_MANIFEST.md",
    "docs/audit/SUBMISSION_READINESS_REPORT.md",
    "docs/audit/FINAL_AUDIT_REPORT.md",
    "docs/audit/FINAL_AUDIT_V2.md",
    ".streamlit/config.toml",
    "reports/test_view_log.md",
)
KEEP_FOLDERS = ("data/raw", "data/processed", "models", "reports/figures", "reports/metrics")  # each gets a .gitkeep
SOURCE_DIRS = ("src", "scripts", "app", "tests")
SOURCE_SUFFIXES = (".py",)
SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "env"}
LARGE_METRIC_PREFIXES = ("oof_window_", "val_window_")
EXCLUDED_MODEL_NAMES = {"random_forest.joblib"}
MAX_FIGURE_BYTES = 400 * 1024

FIXED_TIME = (2000, 1, 1, 0, 0, 0)  # the zip format cannot go below 1980
FIXED_MODE = 0o100644 << 16         # regular file, rw-r--r--, in the "external attributes" field
COMPRESS_LEVEL = 9


def shipped_files(root: Path = PROJECT_ROOT) -> list[str]:
    """Project-relative paths (forward slashes, sorted) of every file that goes into the zip.

    Raises FileNotFoundError, naming the file, when a required file is missing.
    """
    paths: set[str] = set()
    for name in ROOT_FILES:
        if not (root / name).is_file():
            raise FileNotFoundError(f"required file is missing: {name}")
        paths.add(name)
    for folder in KEEP_FOLDERS:  # the placeholder is created if it is not there yet, so the folders always ship
        keep = root / folder / ".gitkeep"
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.touch()
        paths.add(f"{folder}/.gitkeep")
    for folder in SOURCE_DIRS:
        base = root / folder
        if not base.is_dir():
            raise FileNotFoundError(f"required folder is missing: {folder}")
        for path in base.rglob("*"):
            relative = path.relative_to(root)
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in relative.parts):
                continue
            if "sample_data" in relative.parts and path.suffix in (".csv", ".json"):
                paths.add(relative.as_posix())
            elif path.suffix in SOURCE_SUFFIXES and "sample_data" not in relative.parts:
                paths.add(relative.as_posix())

    # All markdown documentation under docs/
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for path in docs_dir.glob("*.md"):
            if path.is_file():
                paths.add(path.relative_to(root).as_posix())

    # Small result tables and metadata in reports/extra/
    extra_dir = root / "reports" / "extra"
    if extra_dir.is_dir():
        for path in extra_dir.rglob("*"):
            if path.is_file() and path.suffix in (".csv", ".md", ".png", ".json"):
                paths.add(path.relative_to(root).as_posix())

    # Small result tables and JSON summaries in reports/metrics/ (omit multi-MB oof_window_* and val_window_* files)
    metrics_dir = root / "reports" / "metrics"
    if metrics_dir.is_dir():
        for path in metrics_dir.glob("*"):
            if (
                path.is_file()
                and path.suffix in (".csv", ".md", ".json")
                and not path.name.startswith(LARGE_METRIC_PREFIXES)
            ):
                paths.add(path.relative_to(root).as_posix())

    # Referenced FD001 figures under 400 KB and browser verification screenshots
    figures_dir = root / "reports" / "figures"
    if figures_dir.is_dir():
        for path in figures_dir.glob("*_FD001*.png"):
            if path.is_file() and path.stat().st_size < MAX_FIGURE_BYTES:
                paths.add(path.relative_to(root).as_posix())
    shots_dir = figures_dir / "screenshots"
    if shots_dir.is_dir():
        for path in shots_dir.glob("*.png"):
            if path.is_file() and path.stat().st_size < MAX_FIGURE_BYTES:
                paths.add(path.relative_to(root).as_posix())

    # Small pre-trained models (exclude large random_forest.joblib files)
    models_dir = root / "models"
    if models_dir.is_dir():
        for path in models_dir.rglob("*.joblib"):
            if path.is_file() and path.name not in EXCLUDED_MODEL_NAMES:
                paths.add(path.relative_to(root).as_posix())

    return sorted(paths)


def build_zip(output: Path, root: Path = PROJECT_ROOT) -> list[str]:
    """Write the zip (never including `output` itself) and return the project-relative paths it holds."""
    files = [name for name in shipped_files(root) if (root / name).resolve() != output.resolve()]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=COMPRESS_LEVEL) as archive:
        for name in files:
            info = zipfile.ZipInfo(f"{TOP_FOLDER}/{name}", date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix, always, whatever machine builds it
            info.external_attr = FIXED_MODE
            archive.writestr(info, (root / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED,
                             compresslevel=COMPRESS_LEVEL)
    temporary.replace(output)
    return files


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, as lowercase hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Command line. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Build the reproducible project zip.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / DEFAULT_ZIP_NAME, help="zip file to write")
    parser.add_argument("--list", action="store_true", help="only print the files that would be shipped")
    args = parser.parse_args(argv)
    try:
        if args.list:
            print("\n".join(shipped_files()))
            return 0
        files = build_zip(args.output)
    except FileNotFoundError as error:
        print(f"Cannot build: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output} with {len(files)} files under {TOP_FOLDER}/")
    print(f"SHA-256: {sha256_of(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
