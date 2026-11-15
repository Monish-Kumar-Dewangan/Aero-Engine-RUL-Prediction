"""Inference for ONE engine: read and check an uploaded file, load a trained model, predict RUL.

This is the only inference path. The Streamlit app and src/evaluate.py call these functions and
contain no preprocessing or feature code of their own, so serving cannot drift away from training:
every prediction goes   validate -> Preprocessor.transform -> features.build_dataset -> model.predict.

Predictions are clipped to [0, rul_cap]: a model trained on capped labels cannot say "more than the
cap", so a predicted 125 means "125 or more". Reads only saved models and saved selection summaries;
it never reads any official evaluation file (rule R4).
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, data_loader, features, selection, uncertainty

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = list(data_loader.ALL_COLS)  # the 26 column names, in file order
REQUIRED_ARTIFACT_KEYS = ("model", "preprocessor", "feature_cols", "window_size", "rul_cap", "subset", "model_name", "flat")
_MODEL_ORDER = ["ridge", "random_forest", "xgboost", "deep_cnn", "deep_lstm", "dummy_mean"]  # display order
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_]+$")  # model names become file names, so keep them plain


# ---------------------------------------------------------------- which models exist, which is the default
def _check_subset(subset: str) -> None:
    if subset not in config.VALID_SUBSETS:
        raise ValueError(f"subset must be one of {config.VALID_SUBSETS}, got {subset!r}")


def list_available_models(subset: str) -> list[str]:
    """Names of the trained models saved for a subset, simplest first (reference models last)."""
    _check_subset(subset)
    folder = config.MODELS_DIR / subset
    names = [path.stem for path in folder.glob("*.joblib")] if folder.exists() else []
    known = [name for name in _MODEL_ORDER if name in names]
    return known + sorted(name for name in names if name not in _MODEL_ORDER)


def best_model_name(subset: str) -> str | None:
    """The default model chosen by the predeclared rule in src/selection.py (None if nothing is trained)."""
    _check_subset(subset)
    return selection.default_model_name(subset, config.load_config())


def default_model_reason(subset: str) -> str:
    """One plain sentence explaining the default choice, from src/selection.py."""
    _check_subset(subset)
    return selection.default_model_reason(subset, config.load_config())


# ---------------------------------------------------------------- loading a saved model
def _check_artifact(artifact) -> None:
    """Raise ValueError unless artifact is a dict holding every key that inference needs."""
    if not isinstance(artifact, dict):
        raise ValueError("A model artifact must be the dict made by src/train.py, not "
                         f"{type(artifact).__name__}.")
    missing = [key for key in REQUIRED_ARTIFACT_KEYS if key not in artifact]
    if missing:
        raise ValueError(f"The model artifact is missing key(s): {', '.join(missing)}. "
                         "Re-create it with `python -m src.train`.")


def load_artifact(subset: str, model_name: str, models_dir: Path | None = None) -> dict:
    """Load models/<subset>/<model_name>.joblib and check that it has everything inference needs."""
    _check_subset(subset)
    if not _SAFE_NAME.match(model_name):
        raise ValueError(f"Invalid model name {model_name!r}: use letters, digits and underscores only.")
    path = (models_dir or config.MODELS_DIR) / subset / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No trained model {model_name!r} for {subset} (looked for {path}). "
                                "Run `python -m src.train` first.")
    try:
        artifact = joblib.load(path)
    except ImportError:
        raise  # e.g. a deep model needs PyTorch: that message already says what to do
    except Exception as error:
        raise ValueError(f"Could not read {path.name}: {error}. Re-create it with `python -m src.train`.") from error
    _check_artifact(artifact)
    if artifact["subset"] != subset or artifact["model_name"] != model_name:
        raise ValueError(f"{path.name} holds model {artifact['model_name']!r} for {artifact['subset']}, "
                         f"not {model_name!r} for {subset}. Re-create it with `python -m src.train`.")
    return artifact


# ---------------------------------------------------------------- checking the uploaded data
def _drop_header_row(frame: pd.DataFrame) -> pd.DataFrame:
    """If the first row is a header (every cell is text, none a number), remove it."""
    first = frame.iloc[0]
    if first.notna().all() and pd.to_numeric(first, errors="coerce").isna().all():
        return frame.iloc[1:]
    return frame


def _first_few(values, limit: int = 5) -> str:
    """'1, 2, 3 ...' for messages: at most `limit` values."""
    values = list(values)
    shown = ", ".join(str(v) for v in values[:limit])
    return shown + (" ..." if len(values) > limit else "")


def validate_engine_df(df: pd.DataFrame) -> pd.DataFrame:
    """Check that df holds ONE engine in the 26-column C-MAPSS layout and return it sorted by cycle.

    Accepts the columns with names or without (matched by POSITION), and a header row as the first row.
    Raises ValueError with a specific message for: no rows, wrong column count, non-numeric values,
    missing or infinite values, non-whole or non-positive unit_id/cycle, more than one unit_id, duplicate cycles.
    Idempotent: validating an already validated frame returns the same data.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Expected a table (DataFrame) holding one engine's data.")
    if len(df) == 0:
        raise ValueError("The data has no rows. Provide one row per cycle for a single engine.")
    if df.shape[1] != len(REQUIRED_COLUMNS):
        raise ValueError(f"Expected {len(REQUIRED_COLUMNS)} columns (unit_id, cycle, 3 operating settings, "
                         f"21 sensors) but found {df.shape[1]}.")

    labels = [str(label).strip() for label in df.columns]
    if sorted(labels) == sorted(REQUIRED_COLUMNS):  # the columns carry the right names, in any order
        frame = df.copy()
        frame.columns = labels
        frame = frame[REQUIRED_COLUMNS]
    else:  # no usable names: trust the position, and drop a header row if the file had one
        frame = df.copy()
        frame.columns = REQUIRED_COLUMNS
        frame = _drop_header_row(frame)
        if len(frame) == 0:
            raise ValueError("The data has a header but no rows. Provide one row per cycle for a single engine.")

    numbers = frame.apply(pd.to_numeric, errors="coerce")
    not_a_number = numbers.isna() & frame.notna()  # had a value, but it is not numeric
    if not_a_number.to_numpy().any():
        row, col = (int(i[0]) for i in np.where(not_a_number.to_numpy()))
        raise ValueError(f"Non-numeric value {frame.iloc[row, col]!r} in column '{REQUIRED_COLUMNS[col]}' "
                         f"(data row {row + 1}). All 26 columns must contain numbers.")
    missing = [c for c in REQUIRED_COLUMNS if numbers[c].isna().any()]
    if missing:
        raise ValueError(f"Missing values (empty cells or NaN) in column(s): {_first_few(missing)}.")
    infinite = [c for c in REQUIRED_COLUMNS if np.isinf(numbers[c]).any()]
    if infinite:
        raise ValueError(f"Infinite values in column(s): {_first_few(infinite)}.")
    for name in ("unit_id", "cycle"):
        if (numbers[name] % 1 != 0).any():
            raise ValueError(f"Column '{name}' must contain whole numbers.")
    if (numbers["cycle"] < 1).any():
        raise ValueError("Column 'cycle' must contain positive whole numbers (the first cycle is 1).")

    units = sorted(numbers["unit_id"].unique())
    if len(units) > 1:
        raise ValueError(f"Expected ONE engine but unit_id has {len(units)} different values "
                         f"({_first_few(int(u) for u in units)}). Provide one engine at a time.")
    repeated = sorted(numbers.loc[numbers["cycle"].duplicated(), "cycle"].unique())
    if repeated:
        raise ValueError(f"Duplicate cycle numbers: {_first_few(int(c) for c in repeated)}. "
                         "Each cycle may appear only once.")

    numbers = numbers.astype({"unit_id": "int64", "cycle": "int64"}).sort_values("cycle").reset_index(drop=True)
    if len(numbers) > 1 and (np.diff(numbers["cycle"]) != 1).any():
        logger.warning("Cycle numbers are not consecutive; windows are built from the rows in cycle order.")
    return numbers


def read_engine_csv(file_or_path) -> pd.DataFrame:
    """Read ONE engine from a path or an uploaded file object and return it validated and sorted by cycle.

    Values may be separated by commas, semicolons or whitespace (the raw C-MAPSS files use spaces),
    with or without a header row, and blank lines are ignored. Raises ValueError for an empty or
    unreadable file, uneven rows, or anything validate_engine_df rejects.
    """
    if hasattr(file_or_path, "read"):  # an open file or a Streamlit upload
        data = file_or_path.read()
        try:
            file_or_path.seek(0)  # leave the file reusable
        except (AttributeError, OSError):
            pass
    else:
        path = Path(file_or_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig") if isinstance(data, bytes) else str(data)
    except UnicodeDecodeError as error:
        raise ValueError("The file is not UTF-8 text. Upload a plain .csv or .txt file.") from error

    rows, widths = [], []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        delimiter = "," if "," in line else ";" if ";" in line else None
        if delimiter:
            cells = [cell.strip() for cell in line.rstrip(delimiter + " \t").split(delimiter)]
        else:
            cells = line.split()
        rows.append([cell if cell != "" else np.nan for cell in cells])
        widths.append((line_no, len(cells)))
    if not rows:
        raise ValueError("The file is empty.")
    for line_no, width in widths:
        if width != widths[0][1]:
            raise ValueError(f"Line {line_no} has {width} values but line {widths[0][0]} has {widths[0][1]}; "
                             "every line needs the same number of values.")
    # A named header is a schema: preserve its association with each value so
    # validate_engine_df can reorder named columns into the training order.
    # Headerless files retain the documented positional C-MAPSS layout.
    header = [cell.strip() if isinstance(cell, str) else "" for cell in rows[0]]
    if len(header) == len(REQUIRED_COLUMNS) and sorted(header) == sorted(REQUIRED_COLUMNS):
        return validate_engine_df(pd.DataFrame(rows[1:], columns=header))
    return validate_engine_df(pd.DataFrame(rows))


# ---------------------------------------------------------------- predicting
def _window_features(artifact: dict, engine: pd.DataFrame, last_only: bool) -> tuple:
    """The one shared path: preprocess, then window and summarise exactly as in training."""
    transformed = artifact["preprocessor"].transform(engine)
    feature_set = artifact.get("feature_set", "v1")
    x, _, meta, _ = features.build_dataset(transformed, artifact["feature_cols"], artifact["window_size"],
                                           flat=artifact["flat"], last_only=last_only, feature_set=feature_set)
    return x, meta


def predict_engine(artifact: dict, engine_df: pd.DataFrame) -> pd.DataFrame:
    """One prediction per cycle: columns cycle, rul_raw (model output), rul_pred (clipped to [0, rul_cap]).

    The prediction at cycle c uses only cycles up to c (causal windows), so it equals what the model
    would say if the engine had been cut at c.
    """
    _check_artifact(artifact)
    engine = validate_engine_df(engine_df)
    x, meta = _window_features(artifact, engine, last_only=False)
    raw = np.asarray(artifact["model"].predict(x), dtype=float)
    return pd.DataFrame({"cycle": meta["cycle"].to_numpy(), "rul_raw": raw,
                         "rul_pred": np.clip(raw, 0.0, artifact["rul_cap"])})


def health_status(rul: float, thresholds: dict) -> str:
    """'Critical' if rul <= thresholds['critical'], 'Warning' if rul <= thresholds['warning'], else 'Healthy'."""
    if isinstance(rul, bool) or not isinstance(rul, (int, float, np.integer, np.floating)) or not math.isfinite(rul):
        raise ValueError(f"rul must be a finite number, got {rul!r}")
    try:
        critical, warning = thresholds["critical"], thresholds["warning"]
    except (KeyError, TypeError) as error:
        raise ValueError("thresholds must be a dict with the keys 'critical' and 'warning'.") from error
    if not critical < warning:
        raise ValueError(f"thresholds need critical < warning, got critical={critical}, warning={warning}")
    if rul <= critical:
        return "Critical"
    if rul <= warning:
        return "Warning"
    return "Healthy"


def predict_latest(artifact: dict, engine_df: pd.DataFrame, thresholds: dict | None = None) -> dict:
    """The prediction at the engine's latest cycle.

    Returns cycle, rul_raw, rul_pred (clipped), health (see health_status) and short_history, which is
    True when fewer than window_size cycles were supplied so the window had to be padded.
    thresholds defaults to config.yaml health_thresholds.
    """
    _check_artifact(artifact)
    engine = validate_engine_df(engine_df)
    x, meta = _window_features(artifact, engine, last_only=True)
    raw = float(np.asarray(artifact["model"].predict(x), dtype=float)[0])
    clipped = float(np.clip(raw, 0.0, artifact["rul_cap"]))
    if thresholds is None:
        thresholds = config.load_config()["health_thresholds"]
    return {"cycle": int(meta["cycle"].iloc[0]), "rul_raw": raw, "rul_pred": clipped,
            "health": health_status(clipped, thresholds), "short_history": len(engine) < artifact["window_size"]}


def get_conformal_quantiles(subset: str, model_name: str,
                            metrics_dir: Path | None = None) -> tuple[float | None, float | None]:
    """Return (q80, q90) split-conformal quantiles calibrated from saved OOF cuts, or (None, None)."""
    try:
        q80 = uncertainty.calibrate_from_oof(subset, model_name, metrics_dir=metrics_dir, unit="cut", alpha=0.20)
        q90 = uncertainty.calibrate_from_oof(subset, model_name, metrics_dir=metrics_dir, unit="cut", alpha=0.10)
        return float(q80), float(q90)
    except Exception:
        return None, None


def interval_band_for_prediction(subset: str, model_name: str, y_pred: np.ndarray | pd.Series | float,
                                 rul_cap: float = 125.0, metrics_dir: Path | None = None) -> dict:
    """Compute 80% and 90% split-conformal interval bounds clipped to [0, rul_cap]."""
    q80, q90 = get_conformal_quantiles(subset, model_name, metrics_dir=metrics_dir)
    if q80 is None or q90 is None:
        return {}
    lo80, hi80 = uncertainty.predict_intervals(y_pred, q80, rul_cap=rul_cap)
    lo90, hi90 = uncertainty.predict_intervals(y_pred, q90, rul_cap=rul_cap)
    return {
        "q80": q80,
        "q90": q90,
        "lo80": lo80,
        "hi80": hi80,
        "lo90": lo90,
        "hi90": hi90,
    }


def predict_with_intervals(artifact: dict, engine_df: pd.DataFrame, thresholds: dict | None = None) -> dict:
    """Extend predict_latest with 80% and 90% split-conformal prediction intervals."""
    latest = predict_latest(artifact, engine_df, thresholds)
    intervals = interval_band_for_prediction(
        artifact["subset"], artifact["model_name"], latest["rul_pred"], rul_cap=artifact["rul_cap"]
    )
    if intervals:
        intervals["width80"] = float(intervals["hi80"] - intervals["lo80"])
        intervals["width90"] = float(intervals["hi90"] - intervals["lo90"])
    latest["intervals"] = intervals
    return latest


def get_sensor_importance(subset: str, model_name: str, extra_dir: Path | None = None) -> pd.DataFrame | None:
    """Load saved validation permutation importance table for (subset, model_name) if available."""
    base = extra_dir or (config.PROJECT_ROOT / "reports" / "extra")
    path = base / f"permutation_importance_{subset}_{model_name}.csv"
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def main() -> None:
    """Smoke test: list the trained models, show the default, and predict one TRAINING engine cut in half."""
    cfg = config.load_config()
    subset = cfg["subset"]
    names = list_available_models(subset)
    if not names:  # nothing to demonstrate: stop with a message and a non-zero exit code
        raise SystemExit(f"No trained models found for {subset}. Run `python -m src.train` first.")
    logger.info("Trained models for %s: %s", subset, names)
    default = best_model_name(subset)
    logger.info("Default model: %s. %s", default, default_model_reason(subset))
    try:
        artifact = load_artifact(subset, default if default in names else names[0])
        engine = data_loader.load_train(subset)
        engine = engine[engine["unit_id"] == engine["unit_id"].min()]
        cut = len(engine) // 2
        latest = predict_latest(artifact, engine.iloc[:cut])
    except (FileNotFoundError, ValueError, ImportError) as error:
        raise SystemExit(str(error)) from error
    logger.info("Demo on %s engine %d cut at cycle %d (a TRAINING engine, so this is NOT an accuracy check): "
                "predicted RUL %.1f, health %s, true RUL %d",
                subset, int(engine["unit_id"].iloc[0]), latest["cycle"], latest["rul_pred"], latest["health"],
                len(engine) - cut)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
