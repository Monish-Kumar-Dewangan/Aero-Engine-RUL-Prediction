"""Aero-engine RUL analytics dashboard (Streamlit), one self-contained file. Run from the project root:

    python -m streamlit run app/streamlit_app.py

Eight sections, chosen from the left sidebar: Overview, Predict RUL, Dataset Explorer, Exploratory Data Analysis,
Preprocessing & Features, Model Performance, Prediction Diagnostics, Methodology & Limitations.

Where the numbers come from (the dashboard computes no model result of its own):
  * a prediction goes through src.predict (validate -> preprocess -> features -> saved model), the same code path
    that src/evaluate.py uses; the dashboard holds no preprocessing, feature or modelling code;
  * model-comparison tables, cross-validation summaries, saved predictions and error analysis are READ from
    reports/metrics, where `python -m src.train`, `src.evaluate` and `src.error_analysis` wrote them;
  * exploration uses the TRAINING file only (through data_loader.load_train); no official test file is ever opened
    here: official-test numbers are read only from the reports that src/evaluate.py already wrote;
  * the default model and its reason come from src.selection (the predeclared rule); the dashboard never re-ranks.
It never trains a model and never writes a model or a report. A missing artifact gives an "unavailable" message.

The file has four parts, in this order: (1) read-only data access, (2) matplotlib charts, (3) page helpers,
(4) the eight pages and main(). Parts 1 and 2 use no Streamlit calls.
"""
from __future__ import annotations

import hashlib
import html
import inspect
import json
import re
import sys
from pathlib import Path

# `streamlit run app/streamlit_app.py` puts app/ (not the project root) on the import path: add the root once.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src import config, data_loader, predict, selection  # noqa: E402

# ==============================================================================================================
# PART 1: read-only data access (saved reports and the TRAINING file)
# ==============================================================================================================

# ---------------------------------------------------------------- the five evaluation units (never mixed in one table)
EVAL_UNITS = ("test_last_window", "val_cut", "val_window", "cv_oof_cut", "cv_oof_window")
UNIT_LABELS = {
    "test_last_window": "Official test, last window per engine",
    "val_cut": "Validation engines, simulated cut points",
    "val_window": "Validation engines, every window",
    "cv_oof_cut": "Cross-validation out-of-fold, simulated cut points",
    "cv_oof_window": "Cross-validation out-of-fold, every window",
}
UNIT_NOTES = {
    "test_last_window": "The official test engines, scored once at the end. Reported, never used to choose a model.",
    "val_cut": "Training engines held out for validation. Optimistic: the same cuts drove early stopping and model selection.",
    "val_window": "Training engines held out for validation, every window. Optimistic for the same reason.",
    "cv_oof_cut": "Each prediction comes from a model that never saw that engine; cut points mimic the test protocol.",
    "cv_oof_window": "Each prediction comes from a model that never saw that engine; every window, so a different distribution from the test.",
}
ERROR_SOURCE = {"test_last_window": "test", "val_cut": "val_cut", "val_window": "val_window",
                "cv_oof_cut": "cv_oof_cut", "cv_oof_window": "cv_oof_window"}
_PREDICTION_FILES = {"val_cut": "val_cut_{subset}_{model}.csv", "val_window": "val_window_{subset}_{model}.csv",
                     "cv_oof_cut": "oof_cut_{subset}_{model}.csv", "cv_oof_window": "oof_window_{subset}_{model}.csv"}
_TEST_PREDICTIONS = "test_predictions_{subset}_{model}.csv"
_COMPARISON_COLUMNS = ("model", "eval_unit", "protocol", "n_samples", "mae", "rmse", "r2", "nasa_score_sum",
                       "nasa_score_mean", "n_true_rul_above_cap")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_]+$")
SETTING_COLS = list(data_loader.SETTING_COLS)  # the 3 operating settings
SENSOR_COLS = list(data_loader.SENSOR_COLS)    # the 21 sensors
_SETTINGS, _SENSORS = SETTING_COLS, SENSOR_COLS


# ---------------------------------------------------------------- small helpers
def _check(subset: str, model: str | None = None) -> None:
    """Refuse an unknown subset or an unsafe model name (they become part of file names)."""
    if subset not in config.VALID_SUBSETS:
        raise ValueError(f"subset must be one of {config.VALID_SUBSETS}, got {subset!r}")
    if model is not None and not _SAFE_NAME.match(model):
        raise ValueError(f"Invalid model name {model!r}: use letters, digits and underscores only.")


def _read_table(path: Path) -> pd.DataFrame | None:
    """The CSV at path, None if the file is not there, ValueError (naming the file) if it cannot be read."""
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"{path.name} could not be read: {error}. Re-create it by running the pipeline again.") from error


def file_signature(path: Path) -> tuple:
    """(path, modified time, size) of a file, or (path, None, None): a cache key that changes when the file changes."""
    try:
        stat = Path(path).stat()
    except OSError:
        return (str(path), None, None)
    return (str(path), stat.st_mtime_ns, stat.st_size)


def reports_signature(subset: str) -> tuple:
    """A cache key for every saved report of a subset: it changes when any report is added, removed or rewritten."""
    _check(subset)
    folder = config.METRICS_DIR
    files = sorted(folder.glob(f"*_{subset}_*")) + sorted(folder.glob(f"*_{subset}.*")) if folder.is_dir() else []
    return (str(folder), tuple(file_signature(f) for f in files))


# ---------------------------------------------------------------- saved reports
def model_comparison(subset: str) -> pd.DataFrame | None:
    """reports/metrics/model_comparison_<subset>.csv (all models, all evaluation units), or None."""
    _check(subset)
    table = _read_table(config.METRICS_DIR / f"model_comparison_{subset}.csv")
    if table is None:
        return None
    missing = [c for c in _COMPARISON_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"model_comparison_{subset}.csv lacks column(s): {', '.join(missing)}. "
                         "Re-create it with `python -m src.evaluate`.")
    return table


def cv_summary(subset: str, model: str) -> dict | None:
    """reports/metrics/cv_summary_<subset>_<model>.json as a dict, or None."""
    _check(subset, model)
    path = config.METRICS_DIR / f"cv_summary_{subset}_{model}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name} could not be read: {error}. Re-create it with `python -m src.train`.") from error
    return data if isinstance(data, dict) else None


def predictions(subset: str, model: str, unit: str) -> pd.DataFrame | None:
    """Saved predictions of one model for one evaluation unit, in one shape, or None when the report is missing.

    Columns: unit_id, cycle (missing for the official test: one sample per engine), y_true (capped, Protocol A),
    y_true_uncapped (Protocol B), y_pred (clipped to the cap), error = y_pred - y_true (positive = predicted late).
    """
    _check(subset, model)
    if unit not in EVAL_UNITS:
        raise ValueError(f"unit must be one of {EVAL_UNITS}, got {unit!r}")
    if unit == "test_last_window":
        raw = _read_table(config.METRICS_DIR / _TEST_PREDICTIONS.format(subset=subset, model=model))
        if raw is None:
            return None
        needed = ("unit_id", "rul_true_uncapped", "rul_true_capped", "rul_pred")
        if any(c not in raw.columns for c in needed):
            raise ValueError("The saved test predictions lack a required column. Re-create them with `python -m src.evaluate`.")
        frame = pd.DataFrame({"unit_id": raw["unit_id"], "cycle": np.nan, "y_true": raw["rul_true_capped"],
                              "y_true_uncapped": raw["rul_true_uncapped"], "y_pred": raw["rul_pred"]})
    else:
        raw = _read_table(config.METRICS_DIR / _PREDICTION_FILES[unit].format(subset=subset, model=model))
        if raw is None:
            return None
        needed = ("unit_id", "cycle", "y_true", "y_true_uncapped", "y_pred")
        if any(c not in raw.columns for c in needed):
            raise ValueError("A saved prediction report lacks a required column. Re-create it with `python -m src.train`.")
        frame = raw[list(needed)].copy()
    frame["error"] = frame["y_pred"] - frame["y_true"]
    return frame


def error_analysis(subset: str, model: str, unit: str) -> pd.DataFrame | None:
    """reports/extra/error_analysis/ or reports/metrics/ error_analysis_<subset>_<model>_<source>.csv."""
    _check(subset, model)
    if unit not in EVAL_UNITS:
        raise ValueError(f"unit must be one of {EVAL_UNITS}, got {unit!r}")
    fname = f"error_analysis_{subset}_{model}_{ERROR_SOURCE[unit]}.csv"
    if config.METRICS_DIR == config.PROJECT_ROOT / "reports" / "metrics":
        extra_path = config.PROJECT_ROOT / "reports" / "extra" / "error_analysis" / fname
        if extra_path.is_file():
            return _read_table(extra_path)
    return _read_table(config.METRICS_DIR / fname)


def saved_figures(subset: str) -> list[Path]:
    """The figures src/visualize.py already drew for this subset, sorted by name (empty if none)."""
    _check(subset)
    folder = config.FIG_DIR
    return sorted(folder.glob(f"*_{subset}*.png")) if folder.is_dir() else []


def models_with_results(subset: str, unit: str, models: list[str]) -> list[str]:
    """The given models that have a saved prediction report for this evaluation unit."""
    found = []
    for name in models:
        try:
            if predictions(subset, name, unit) is not None:
                found.append(name)
        except ValueError:
            continue
    return found


# ---------------------------------------------------------------- the training data (exploration only)
def train_file(subset: str) -> Path:
    """Where train_<subset>.txt lives (it may not exist)."""
    _check(subset)
    return config.RAW_DIR / f"train_{subset}.txt"


def quick_counts(subset: str) -> dict | None:
    """Engines and rows in the training file (reads two columns only), or None if the file is not there."""
    path = train_file(subset)
    if not path.is_file():
        return None
    ids = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1])
    return {"engines": int(ids[0].nunique()), "rows": int(len(ids))}


def training_frame(subset: str, cap: float) -> pd.DataFrame:
    """The training data with `rul` (capped) and `rul_uncapped`, via the project's own loader and label functions.

    Raises FileNotFoundError (with the loader's own instructions) when the file is missing.
    """
    _check(subset)
    frame = data_loader.load_train(subset)
    frame = data_loader.add_rul(frame, cap)
    return data_loader.add_uncapped_rul(frame)


def dataset_summary(frame: pd.DataFrame) -> dict:
    """Counts for the KPI cards: engines, rows, sensors, settings, missing values, duplicates, lifetimes."""
    lifetimes = frame.groupby("unit_id")["cycle"].max()
    return {"engines": int(frame["unit_id"].nunique()), "rows": int(len(frame)),
            "sensors": len(_SENSORS), "settings": len(_SETTINGS),
            "missing": int(frame[data_loader.ALL_COLS].isna().sum().sum()),
            "duplicate_rows": int(frame.duplicated(data_loader.ALL_COLS).sum()),
            "duplicate_keys": int(frame.duplicated(["unit_id", "cycle"]).sum()),
            "life_min": int(lifetimes.min()), "life_median": float(lifetimes.median()), "life_max": int(lifetimes.max())}


def schema_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per column: role, dtype, missing, distinct values, min, mean, max, std."""
    rows = []
    for column in data_loader.ALL_COLS:
        series = frame[column]
        role = "identifier" if column == "unit_id" else "time (cycles)" if column == "cycle" else \
            "operating setting" if column in _SETTINGS else "sensor"
        rows.append({"column": column, "role": role, "dtype": str(series.dtype), "missing": int(series.isna().sum()),
                     "distinct": int(series.nunique()), "min": float(series.min()), "mean": float(series.mean()),
                     "max": float(series.max()), "std": float(series.std(ddof=0))})
    return pd.DataFrame(rows)


def engine_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: lifetime in cycles and the mean of each operating setting."""
    grouped = frame.groupby("unit_id")
    table = grouped["cycle"].max().rename("lifetime_cycles").to_frame()
    table["rows"] = grouped.size()
    for column in _SETTINGS:
        table[f"mean_{column}"] = grouped[column].mean()
    return table.reset_index()


def varying_sensors(frame: pd.DataFrame, threshold: float = 1e-6) -> list[str]:
    """Sensors whose overall std is at least `threshold` (descriptive only; the real choice is the saved preprocessor's).

    A tiny threshold rather than "> 0": a sensor that is constant up to floating-point noise is still a constant.
    """
    return [c for c in _SENSORS if float(frame[c].std(ddof=0)) >= threshold]


def constant_sensors(frame: pd.DataFrame, threshold: float = 1e-6) -> list[str]:
    """Sensors that are constant in this data (std below `threshold`)."""
    return [c for c in _SENSORS if c not in varying_sensors(frame, threshold)]


def sensor_rul_correlation(frame: pd.DataFrame) -> pd.Series:
    """Pearson correlation of each varying sensor with the capped RUL, sorted by absolute size."""
    values = frame[varying_sensors(frame)].corrwith(frame["rul"])
    return values.reindex(values.abs().sort_values(ascending=False).index)


def smoothed(frame: pd.DataFrame, columns: list[str], window: int) -> pd.DataFrame:
    """A copy where each column is replaced by its trailing rolling mean over `window` cycles, engine by engine.

    For looking at trends through sensor noise; a window of 1 returns the values unchanged. Display only: no model sees this.
    """
    if window <= 1:
        return frame.copy()
    result = frame.sort_values(["unit_id", "cycle"]).copy()
    for column in columns:
        result[column] = result.groupby("unit_id")[column].transform(lambda s: s.rolling(window, min_periods=1).mean())
    return result


# ---------------------------------------------------------------- facts read from a saved model artifact
def artifact_facts(artifact: dict) -> dict:
    """Kept and dropped sensors, feature count and window statistics of a saved model (nothing is recomputed)."""
    kept = list(artifact["preprocessor"].selected_sensors_)
    names = list(artifact.get("feature_names") or [])
    stats = []
    for name in names:
        suffix = name.rsplit("_", 1)[-1]
        if suffix not in stats:
            stats.append(suffix)
    return {"kept": kept, "dropped": [c for c in _SENSORS if c not in kept], "n_features": len(names) or None,
            "stats": stats, "window_size": int(artifact["window_size"]), "rul_cap": float(artifact["rul_cap"]),
            "n_clusters": int(artifact["preprocessor"].n_clusters), "flat": bool(artifact.get("flat"))}


def cluster_stats(artifact: dict) -> dict[str, pd.DataFrame]:
    """The per-cluster mean and std of the kept sensors that the preprocessor learned from its training engines."""
    pre = artifact["preprocessor"]
    kept = list(pre.selected_sensors_)
    return {key: pre.cluster_stats_[key][kept].copy() for key in ("mean", "std")}


# ---------------------------------------------------------------- tables for the pages
def unit_table(comparison: pd.DataFrame, unit: str, protocol: str | None = None) -> pd.DataFrame:
    """The rows of the comparison table for ONE evaluation unit (and one protocol, for the official test)."""
    if unit not in EVAL_UNITS:
        raise ValueError(f"unit must be one of {EVAL_UNITS}, got {unit!r}")
    rows = comparison[comparison["eval_unit"] == unit]
    if unit == "test_last_window" and protocol is not None:
        rows = rows[rows["protocol"] == protocol]
    return rows.reset_index(drop=True)


def early_late_shares(frame: pd.DataFrame) -> dict:
    """Share of predictions that are early (error < 0), late (error > 0) or exact, from a saved prediction table."""
    n = len(frame)
    if n == 0:
        return {"early": float("nan"), "late": float("nan"), "n": 0}
    return {"early": float((frame["error"] < 0).mean()), "late": float((frame["error"] > 0).mean()), "n": int(n)}


def per_engine_errors(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: samples, mean error (signed), mean absolute error, worst absolute error."""
    grouped = frame.assign(abs_error=frame["error"].abs()).groupby("unit_id")
    table = pd.DataFrame({"samples": grouped.size(), "mean_error": grouped["error"].mean(),
                          "mean_abs_error": grouped["abs_error"].mean(), "worst_abs_error": grouped["abs_error"].max()})
    return table.sort_values("mean_abs_error", ascending=False).reset_index()


def near_failure(frame: pd.DataFrame, limit: float = 30.0) -> pd.DataFrame:
    """The saved predictions whose true (capped) RUL is at or below `limit` cycles."""
    return frame[frame["y_true"] <= limit]

# ==============================================================================================================
# PART 2: charts (matplotlib, dark card palette)
# ==============================================================================================================

BG = "#1C1F26"        # card surface
TEXT = "#E6E8EC"
MUTED = "#9AA3B2"
GRID = "#2E333D"
CYAN, PURPLE, PINK, GREEN, AMBER, RED = "#22D3EE", "#A78BFA", "#F472B6", "#34D399", "#FBBF24", "#F87171"
GREY = "#6B7280"
MODEL_COLORS = {"ridge": CYAN, "random_forest": PURPLE, "xgboost": PINK, "deep_cnn": GREEN, "deep_lstm": AMBER,
                "dummy_mean": GREY}
CHART_HEALTH_COLORS = {"Healthy": GREEN, "Warning": AMBER, "Critical": RED}
SEQUENCE = [CYAN, PURPLE, PINK, GREEN, AMBER, RED]


def model_color(name: str) -> str:
    """The fixed colour of a model (reference models are grey), so a model looks the same on every chart."""
    return MODEL_COLORS.get(name, SEQUENCE[sum(map(ord, name)) % len(SEQUENCE)])


# ---------------------------------------------------------------- shared styling
def _style(ax, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None, grid: str = "y") -> None:
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, alpha=0.8)
        ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10.5, loc="left", pad=8, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)


def _figure(width: float = 6.4, height: float = 3.2, rows: int = 1, cols: int = 1, **kwargs):
    """A Figure with the card background and its axes (a single Axes, or an array when rows*cols > 1)."""
    fig = Figure(figsize=(width, height), facecolor=BG, dpi=110, layout="constrained")
    axes = fig.subplots(rows, cols, **kwargs)
    return fig, axes


def _legend(ax, **kwargs) -> None:
    legend = ax.legend(frameon=False, fontsize=9, **kwargs)
    for text in legend.get_texts():
        text.set_color(MUTED)


def _empty(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes)
    ax.set_axis_off()


# ---------------------------------------------------------------- Predict RUL
def degradation_curve(cycles, rul_pred, cap: float, thresholds: dict,
                      lo80=None, hi80=None, lo90=None, hi90=None) -> Figure:
    """Predicted RUL at every cycle, with Critical/Warning/Healthy bands, optional conformal intervals, and cap line."""
    fig, ax = _figure(7.2, 3.4)
    cycles, rul_pred = np.asarray(cycles, dtype=float), np.asarray(rul_pred, dtype=float)
    critical, warning = float(thresholds["critical"]), float(thresholds["warning"])
    ax.axhspan(0, critical, color=RED, alpha=0.10, linewidth=0)
    ax.axhspan(critical, warning, color=AMBER, alpha=0.08, linewidth=0)
    ax.axhspan(warning, cap, color=GREEN, alpha=0.05, linewidth=0)
    if lo90 is not None and hi90 is not None:
        ax.fill_between(cycles, np.asarray(lo90, dtype=float), np.asarray(hi90, dtype=float),
                        color=CYAN, alpha=0.13, label="90% conformal band")
    if lo80 is not None and hi80 is not None:
        ax.fill_between(cycles, np.asarray(lo80, dtype=float), np.asarray(hi80, dtype=float),
                        color=CYAN, alpha=0.24, label="80% conformal band")
    ax.axhline(cap, color=MUTED, linewidth=0.9, linestyle="--")
    ax.text(cycles.max(), cap * 1.03, f"cap {cap:g}: a prediction at the cap means {cap:g} or more", color=MUTED, fontsize=8,
            va="bottom", ha="right")
    ax.plot(cycles, rul_pred, color=CYAN, linewidth=2.0, label="predicted RUL")
    ax.scatter(cycles[-1:], rul_pred[-1:], color=PINK, s=42, zorder=5, label="latest cycle")
    ax.set_ylim(0, cap * 1.12)
    _style(ax, "Predicted remaining useful life by cycle", "operating cycle", "predicted RUL (cycles)")
    _legend(ax, loc="lower left")
    return fig


def sensor_small_multiples(engine: pd.DataFrame, sensors: list[str]) -> Figure:
    """One small line chart per chosen sensor, two per row, on a shared cycle axis."""
    count = max(len(sensors), 1)
    rows = (count + 1) // 2
    fig, axes = _figure(7.2, 1.9 * rows, rows, 2, sharex=True, squeeze=False)
    flat = axes.ravel()
    for index, ax in enumerate(flat):
        if index < len(sensors):
            ax.plot(engine["cycle"], engine[sensors[index]], color=SEQUENCE[index % len(SEQUENCE)], linewidth=1.4)
            _style(ax, sensors[index], grid="y")
        else:
            ax.set_axis_off()
    for ax in axes[-1]:
        if ax.axison:
            ax.set_xlabel("operating cycle", fontsize=8.5, color=MUTED)
    return fig


# ---------------------------------------------------------------- EDA
def histogram(values, title: str, xlabel: str, color: str = CYAN, bins: int = 30, marker: float | None = None,
              marker_label: str = "", width: float = 5.6) -> Figure:
    """A histogram of one variable, with an optional vertical marker line."""
    fig, ax = _figure(width, 3.0)
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        _empty(ax, "no values")
        return fig
    ax.hist(values, bins=bins, color=color, alpha=0.85, edgecolor=BG, linewidth=0.5)
    if marker is not None:
        ax.axvline(marker, color=AMBER, linestyle="--", linewidth=1.2, label=marker_label)
        if marker_label:
            _legend(ax)
    _style(ax, title, xlabel, "count")
    return fig


def multi_line(frame: pd.DataFrame, x: str, y: str, group: str, title: str, ylabel: str, max_lines: int = 8) -> Figure:
    """One line per group value (for example one per engine) of y against x."""
    fig, ax = _figure(7.2, 3.4)
    for index, (key, part) in enumerate(frame.groupby(group)):
        if index >= max_lines:
            break
        ax.plot(part[x], part[y], color=SEQUENCE[index % len(SEQUENCE)], linewidth=1.3, alpha=0.9, label=f"{'engine' if group == 'unit_id' else group} {key}")
    _style(ax, title, x.replace("_", " "), ylabel)
    _legend(ax, ncols=2, loc="best")
    return fig


def correlation_heatmap(matrix: pd.DataFrame, title: str = "Sensor correlation") -> Figure:
    """A correlation matrix as a colour grid with a colour bar (red = positive, blue = negative)."""
    fig, ax = _figure(6.0, 5.0)
    image = ax.imshow(matrix.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="equal")
    labels = [c.replace("sensor_", "s") for c in matrix.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    _style(ax, title, grid="")
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_edgecolor(GRID)
    return fig


def bar_horizontal(labels, values, title: str, xlabel: str, colors=None) -> Figure:
    """Horizontal bars, largest at the top; negative values are drawn in pink, positive in cyan unless colours are given."""
    fig, ax = _figure(8.5, max(2.2, 0.27 * len(labels) + 0.9))
    values = np.asarray(values, dtype=float)
    colors = colors or [PINK if v < 0 else CYAN for v in values]
    ax.barh(range(len(values)), values, color=colors, height=0.68)
    ax.set_yticks(range(len(values)), [str(label) for label in labels])
    ax.invert_yaxis()
    ax.axvline(0, color=GRID, linewidth=0.8)
    _style(ax, title, xlabel, grid="x")
    return fig


def scatter_pair(x, y, title: str, xlabel: str, ylabel: str, color_by_error: bool = True, diagonal: bool = True,
                 width: float = 5.2, height: float = 4.2) -> Figure:
    """Predicted against true values with the perfect-prediction diagonal; late predictions pink, early cyan."""
    fig, ax = _figure(width, height)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    top = float(max(np.nanmax(x), np.nanmax(y))) if len(x) else 1.0
    if diagonal:
        ax.plot([0, top], [0, top], color=MUTED, linestyle="--", linewidth=1.0)
    if color_by_error:
        late = y > x
        ax.scatter(x[~late], y[~late], s=14, color=CYAN, alpha=0.55, linewidths=0, label="early (predicted < true)")
        ax.scatter(x[late], y[late], s=14, color=PINK, alpha=0.55, linewidths=0, label="late (predicted > true)")
        _legend(ax, loc="upper left")
    else:
        ax.scatter(x, y, s=14, color=CYAN, alpha=0.55, linewidths=0)
    _style(ax, title, xlabel, ylabel, grid="both")
    return fig


# ---------------------------------------------------------------- model performance
def grouped_bars(table: pd.DataFrame, value_col: str, title: str, ylabel: str) -> Figure:
    """One bar per ranked model for one metric (rows of a single evaluation unit).

    A reference model (dummy_mean) is NOT drawn as a bar: its error is so large it would flatten the real differences.
    Its value is written in the corner instead, so the reference is still visible.
    """
    fig, ax = _figure(5.4, 3.2)
    ranked = table[table["model"] != "dummy_mean"]
    reference = table[table["model"] == "dummy_mean"]
    models = list(ranked["model"])
    values = ranked[value_col].astype(float).to_numpy()
    ax.bar(range(len(models)), values, color=[model_color(m) for m in models], width=0.62)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.2f}", ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(models)), [m.replace("_", " ") for m in models])
    low = min(0.0, float(np.nanmin(values))) if len(values) else 0.0
    high = float(np.nanmax(values)) if len(values) else 1.0
    ax.set_ylim(low * 1.15, high * 1.3 if high > 0 else 1.0)
    if len(reference):
        ax.text(0.99, 0.97, f"reference, dummy_mean: {float(reference[value_col].iloc[0]):.2f}", transform=ax.transAxes,
                ha="right", va="top", color=MUTED, fontsize=8.5, style="italic")
    _style(ax, title, None, ylabel)
    return fig


def paired_bars(tables: dict[str, pd.DataFrame], value_col: str, title: str, ylabel: str) -> Figure:
    """Two or more tables (for example protocol A and B) side by side, one bar group per ranked model."""
    fig, ax = _figure(5.4, 3.2)
    tables = {name: table[table["model"] != "dummy_mean"] for name, table in tables.items()}  # reference model: see the table
    labels = list(next(iter(tables.values()))["model"])
    width = 0.8 / len(tables)
    for index, (name, table) in enumerate(tables.items()):
        values = table.set_index("model")[value_col].reindex(labels).astype(float).to_numpy()
        positions = np.arange(len(labels)) + (index - (len(tables) - 1) / 2) * width
        ax.bar(positions, values, width=width * 0.92, color=SEQUENCE[index % len(SEQUENCE)], label=name)
    ax.set_xticks(range(len(labels)), [m.replace("_", " ") for m in labels])
    _style(ax, title, None, ylabel)
    _legend(ax)
    return fig


def fold_chart(folds: dict[str, list[float]], title: str, ylabel: str) -> Figure:
    """The per-fold values of cross-validation, one line per metric, with fold numbers on the x axis."""
    fig, ax = _figure(8.5, 3.0)
    for index, (name, values) in enumerate(folds.items()):
        ax.plot(range(1, len(values) + 1), values, marker="o", color=SEQUENCE[index % len(SEQUENCE)], linewidth=1.6, label=name)
    ax.set_xticks(range(1, max(len(v) for v in folds.values()) + 1))
    _style(ax, title, "fold", ylabel)
    _legend(ax)
    return fig


def selection_chart(ranking: pd.DataFrame) -> Figure:
    """Validation-cut RMSE of each ranked model with the tolerance band above the best one (the predeclared rule)."""
    fig, ax = _figure(8.5, 3.0)
    models = list(ranking["model"])
    values = ranking["val_cut_rmse"].astype(float).to_numpy()
    best, tolerance = float(values.min()), float(ranking["tolerance"].iloc[0])
    ax.axhspan(best, best + tolerance, color=GREEN, alpha=0.18, linewidth=0, label="tolerance band: best + mean CV std")
    ax.bar(range(len(models)), values, color=[model_color(m) for m in models], width=0.6)
    for index, (model, flag) in enumerate(zip(models, ranking["is_default"])):
        ax.text(index, values[index], f"{values[index]:.2f}" + ("\ndefault" if flag else ""), ha="center", va="bottom",
                color=TEXT, fontsize=8)
    ax.set_xticks(range(len(models)), [m.replace("_", " ") for m in models])
    ax.set_ylim(0, values.max() * 1.4)
    _style(ax, "Validation-cut RMSE and the selection tolerance", None, "RMSE (cycles)")
    _legend(ax, loc="upper left")
    return fig


# ---------------------------------------------------------------- diagnostics
def error_by_bin(bins: pd.DataFrame, title: str = "Error by true-RUL range") -> Figure:
    """MAE and RMSE per true-RUL range (low RUL = near failure) with the share of late predictions as a line."""
    fig, ax = _figure(5.6, 3.2)
    labels = list(bins["name"])
    positions = np.arange(len(labels))
    ax.bar(positions - 0.18, bins["mae"], width=0.34, color=CYAN, label="MAE")
    ax.bar(positions + 0.18, bins["rmse"], width=0.34, color=PURPLE, label="RMSE")
    ax.set_xticks(positions, labels)
    _style(ax, title, "true RUL range (cycles)", "error (cycles)")
    twin = ax.twinx()
    twin.plot(positions, bins["frac_late"] * 100.0, color=PINK, marker="o", linewidth=1.5, label="late predictions (%)")
    twin.set_ylim(0, 100)
    twin.set_facecolor("none")
    twin.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "left", "bottom"):
        twin.spines[side].set_visible(False)
    twin.spines["right"].set_color(GRID)
    twin.set_ylabel("late (%)", color=MUTED, fontsize=8.5)
    handles, labels_ = ax.get_legend_handles_labels()
    extra_handles, extra_labels = twin.get_legend_handles_labels()
    try:
        legend = fig.legend(handles + extra_handles, labels_ + extra_labels, frameon=False, fontsize=9, ncols=3,
                            loc="outside lower center")
    except ValueError:  # an older matplotlib without outside legends
        legend = ax.legend(handles + extra_handles, labels_ + extra_labels, frameon=False, fontsize=9, ncols=3, loc="upper center")
    for text in legend.get_texts():
        text.set_color(MUTED)
    return fig


def early_late_bar(early: float, late: float) -> Figure:
    """One stacked bar: share of early (conservative), exact and late (risky) predictions."""
    fig, ax = _figure(9.0, 1.7)
    exact = max(0.0, 1.0 - early - late)
    left = 0.0
    for share, color, label in ((early, CYAN, "early (predicted < true)"), (exact, GREY, "exact"),
                                (late, PINK, "late (predicted > true)")):
        if share > 0:
            ax.barh([0], [share * 100], left=left, color=color, height=0.5, label=f"{label} {share * 100:.0f}%")
            left += share * 100
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    _style(ax, None, "share of predictions (%)", grid="")
    legend = ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper center")
    ax.set_ylim(-0.5, 1.2)
    for text in legend.get_texts():
        text.set_color(MUTED)
    return fig


def rul_cap_illustration(cycles, uncapped, capped, cap: float, engine_id) -> Figure:
    """One training engine: the true RUL line and the capped line the models are trained on."""
    fig, ax = _figure(8.5, 3.0)
    ax.plot(cycles, uncapped, color=MUTED, linewidth=1.4, linestyle="--", label="true RUL (uncapped)")
    ax.plot(cycles, capped, color=CYAN, linewidth=2.0, label=f"training label (capped at {cap:g})")
    _style(ax, f"RUL labels for training engine {engine_id}", "operating cycle", "RUL (cycles)")
    _legend(ax)
    return fig


def error_histogram(series: dict[str, np.ndarray], title: str, xlabel: str = "error = predicted - true (cycles)",
                    bins: int = 30, height: float = 3.2) -> Figure:
    """Overlaid histograms of one or more error series on common bins, with a zero line (right of zero = predicted late)."""
    fig, ax = _figure(5.6, height)
    cleaned = {name: np.asarray(v, dtype=float)[np.isfinite(np.asarray(v, dtype=float))] for name, v in series.items()}
    pooled = np.concatenate([v for v in cleaned.values() if len(v)]) if any(len(v) for v in cleaned.values()) else None
    if pooled is None:
        _empty(ax, "no values")
        return fig
    edges = np.histogram_bin_edges(pooled, bins=bins)
    for index, (name, values) in enumerate(cleaned.items()):
        ax.hist(values, bins=edges, color=SEQUENCE[index % len(SEQUENCE)], alpha=0.65 if len(cleaned) > 1 else 0.85,
                edgecolor=BG, linewidth=0.4, label=name)
    ax.axvline(0, color=AMBER, linestyle="--", linewidth=1.1)
    _style(ax, title, xlabel, "count")
    if len(cleaned) > 1:
        _legend(ax)
    return fig

# ==============================================================================================================
# PART 3 and 4: page helpers, the eight pages, main()
# ==============================================================================================================
MANIFEST_NAME = "samples_manifest.json"
DISCLAIMER = "Research / decision-support prototype. Not a certified maintenance system."
SYNTHETIC_NOTE = "SYNTHETIC: interface demo only, not an accuracy demonstration"
TEST_EXPANDER = "Demo only: taken from the official RUL file"
DEFAULT_RULE_NOTE = "Default from a predeclared simplicity rule, not proof this model is best."
HEALTH_COLORS = {"Healthy": "green", "Warning": "orange", "Critical": "red"}
DEFAULT_SENSORS_SHOWN = 4
PAGE_TITLE = "Aero-engine RUL analytics"

# Documented facts about the four C-MAPSS subsets (NASA's readme), not results.
SUBSET_FACTS = {"FD001": ("1 (sea level)", "1 (HPC degradation)"), "FD002": ("6", "1 (HPC degradation)"),
                "FD003": ("1 (sea level)", "2 (HPC + fan degradation)"), "FD004": ("6", "2 (HPC + fan degradation)")}
WORKFLOW = ("Raw data", "Preprocessing", "Feature engineering", "Model training", "RUL prediction", "Evaluation")

THEME_CSS = """
<style>
.block-container {padding-top: 2.4rem; max-width: 1400px;}
[data-testid="stSidebar"] {background: #16181D; border-right: 1px solid #2E333D;}
[data-testid="stSidebarNav"] a, [data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {border-radius: 10px;}
[data-testid="stMetric"] {background: #1C1F26; border: 1px solid #2E333D; border-top: 3px solid #22D3EE;
  border-radius: 14px; padding: 14px 16px; height: 100%;}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {border-top-color: #A78BFA;}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {border-top-color: #F472B6;}
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {border-top-color: #34D399;}
[data-testid="stColumn"]:nth-child(5) [data-testid="stMetric"] {border-top-color: #FBBF24;}
[data-testid="stMetricLabel"] p {color: #9AA3B2; font-size: .74rem; text-transform: uppercase; letter-spacing: .04em;
  white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.25;}
[data-testid="stMetricValue"] {font-size: 1.35rem; font-weight: 650;}
[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere;
  line-height: 1.2;}
.page-head h1 {font-size: 1.9rem; font-weight: 700; margin: 0 0 2px 0; padding: 0; letter-spacing: -.01em;}
.page-head p {color: #9AA3B2; margin: 0 0 14px 0; font-size: .98rem;}
.card {background: #1C1F26; border: 1px solid #2E333D; border-radius: 14px; padding: 16px 20px; margin: 0 0 12px 0;}
.card h4 {margin: 0 0 6px 0; font-size: 1.02rem; color: #E6E8EC;}
.card p, .card li {color: #B8C0CC; font-size: .92rem; line-height: 1.55; margin: 0 0 4px 0;}
.card ul {margin: 4px 0 0 18px; padding: 0;}
.hero {background: linear-gradient(135deg, #1C1F26 0%, #1F2433 100%); border: 1px solid #2E333D; border-radius: 16px;
  padding: 22px 26px; margin-bottom: 14px;}
.hero h2 {margin: 0 0 6px 0; font-size: 1.35rem;} .hero p {color: #B8C0CC; margin: 0 0 4px 0; line-height: 1.55;}
.eyebrow {color: #22D3EE; font-size: .75rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 600;}
.flow {display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 4px 0 8px 0;}
.flow .step {background: #232730; border: 1px solid #2E333D; border-radius: 10px; padding: 8px 14px; color: #E6E8EC;
  font-size: .88rem;}
.flow .step b {color: #22D3EE; margin-right: 6px;} .flow .arrow {color: #6B7280;}
.pill {display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: .75rem; border: 1px solid #2E333D;
  color: #B8C0CC; margin-right: 6px;}
.pill.cyan {border-color: #22D3EE; color: #22D3EE;} .pill.purple {border-color: #A78BFA; color: #A78BFA;}
.pill.green {border-color: #34D399; color: #34D399;} .pill.amber {border-color: #FBBF24; color: #FBBF24;}
.pill.pink {border-color: #F472B6; color: #F472B6;} .pill.red {border-color: #F87171; color: #F87171;}
.section-label {color: #9AA3B2; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; margin: 18px 0 6px 0;}
</style>
"""


# ---------------------------------------------------------------- bundled samples (plain functions, easy to test)
def sample_dir() -> Path:
    """app/sample_data, the folder scripts/make_samples.py writes to (computed at call time)."""
    return config.PROJECT_ROOT / "app" / "sample_data"


def load_manifest() -> list[dict]:
    """The entries of samples_manifest.json ([] if it is missing or unreadable: samples then simply have no labels)."""
    try:
        samples = json.loads((sample_dir() / MANIFEST_NAME).read_text(encoding="utf-8"))["samples"]
    except (OSError, ValueError, KeyError, TypeError):  # no file, not JSON, or no 'samples' entry
        return []
    if not isinstance(samples, list):
        return []
    return [entry for entry in samples if isinstance(entry, dict) and isinstance(entry.get("file"), str)]


def list_samples(subset: str) -> list[dict]:
    """Bundled samples for this subset: manifest entries whose file exists, then loose CSV files with no entry.

    Each item is {"file": <path>, "label": <text for the menu>, "entry": <manifest entry or None>}.
    """
    folder = sample_dir()
    items, listed = [], set()
    for entry in load_manifest():
        name = Path(entry["file"]).name  # a bare file name only
        listed.add(name)
        if entry.get("subset") == subset and (folder / name).is_file():
            kind = "official test engine" if entry.get("source") == "official_test" else "synthetic"
            items.append({"file": folder / name, "entry": entry, "label": f"{kind}, engine {entry.get('unit_id', '?')}"})
    for path in sorted(folder.glob("*.csv")):  # an empty list if the folder does not exist
        if path.name not in listed:
            items.append({"file": path, "entry": None, "label": f"{path.name} (no manifest entry)"})
    return items


# ---------------------------------------------------------------- small display helpers
def rul_text(rul: float, cap: float) -> str:
    """'42.3', or '>= 125' when the prediction sits at the cap (the model cannot say more than the cap)."""
    return f">= {cap:g}" if rul >= cap else f"{rul:.1f}"


def health_markdown(health: str) -> str:
    """The health word in colour (the word itself is always shown, so colour is never the only signal)."""
    return f":{HEALTH_COLORS[health]}[**{health}**]"


def sensor_options(artifact: dict, engine: pd.DataFrame) -> list[str]:
    """The sensors the model actually uses (its feature columns) that are present in the uploaded data."""
    return [c for c in artifact["feature_cols"] if c in engine.columns]


def degradation_frame(curve: pd.DataFrame) -> pd.DataFrame:
    """The degradation curve as a one-column table indexed by cycle (the clipped prediction, not the raw output)."""
    return curve.set_index("cycle")[["rul_pred"]].rename(columns={"rul_pred": "predicted RUL (cycles)"})


def interpretation(rul: float, cap: float, health: str, thresholds: dict) -> str:
    """One plain sentence for the reader: what the predicted number means (and what it cannot mean)."""
    if rul >= cap:
        size = (f"The model estimates at least {cap:g} operating cycles remain. It cannot say more than {cap:g}, "
                "because it was trained on labels capped at that value.")
    else:
        size = f"The model estimates about {rul:.0f} operating cycles remain before failure."
    band = {"Critical": f"at or below {thresholds['critical']}", "Warning": f"at or below {thresholds['warning']}",
            "Healthy": f"above {thresholds['warning']}"}[health]
    return f"{size} Health is {health} (the predicted RUL is {band}). This is an estimate, not a guarantee."


def accent(index: int) -> str:
    """A rotating accent colour for single-series charts (so neighbouring charts do not all look the same)."""
    return SEQUENCE[index % len(SEQUENCE)]


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _stretch(function) -> dict:
    """The keyword that makes a Streamlit element fill its container (its name differs between Streamlit versions)."""
    parameters = inspect.signature(function).parameters
    if "width" in parameters:
        return {"width": "stretch"}
    return {"use_container_width": True} if "use_container_width" in parameters else {}


def show_figure(figure) -> None:
    """Draw a matplotlib Figure at full width."""
    st.pyplot(figure, clear_figure=True, **_stretch(st.pyplot))


def show_table(frame: pd.DataFrame, **kwargs) -> None:
    """A full-width table without the row index."""
    st.dataframe(frame, hide_index=True, **_stretch(st.dataframe), **kwargs)


# ---------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner=False)
def _cached_artifact(subset: str, model_name: str, saved_at: float) -> dict:
    """Load a model once per (subset, model, file time): retraining changes the time, so the cache refreshes."""
    return predict.load_artifact(subset, model_name)


@st.cache_data(show_spinner="Reading the training data ...")
def _cached_training(subset: str, cap: float, signature: tuple) -> pd.DataFrame:
    """The training data with RUL labels; `signature` (file path, time, size) refreshes the cache when the file changes."""
    return training_frame(subset, cap)


@st.cache_data(show_spinner=False)
def _cached_comparison(subset: str, signature: tuple) -> pd.DataFrame | None:
    return model_comparison(subset)


@st.cache_data(show_spinner=False)
def _cached_predictions(subset: str, model: str, unit: str, signature: tuple) -> pd.DataFrame | None:
    return predictions(subset, model, unit)


@st.cache_data(show_spinner=False)
def _cached_errors(subset: str, model: str, unit: str, signature: tuple) -> pd.DataFrame | None:
    return error_analysis(subset, model, unit)


@st.cache_data(show_spinner=False)
def _cached_counts(subset: str, signature: tuple) -> dict | None:
    return quick_counts(subset)


def _safely(function, *args):
    """(value, None) on success, (None, message) when a saved file exists but is unusable. Never raises for those."""
    try:
        return function(*args), None
    except (ValueError, FileNotFoundError, ImportError) as error:
        return None, str(error)


def comparison_for(subset: str):
    return _safely(_cached_comparison, subset, reports_signature(subset))


def training_for(ctx: dict):
    """(training frame, None) or (None, message): the message says which file is missing and where to put it."""
    cap = float(ctx["cfg"]["rul_cap"])
    return _safely(_cached_training, ctx["subset"], cap, file_signature(train_file(ctx["subset"])))


def artifact_for(ctx: dict):
    """(artifact, None) for the model chosen in the sidebar, or (None, message)."""
    if ctx["model"] is None:
        return None, f"There is no trained model for {ctx['subset']}. Run `python -m src.train`, then reload this page."
    path = config.MODELS_DIR / ctx["subset"] / f"{ctx['model']}.joblib"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return _safely(lambda: _cached_artifact(ctx["subset"], ctx["model"], mtime))


# ---------------------------------------------------------------- shared layout pieces
def subset_evidence_status(subset: str) -> tuple[str, str, str]:
    """Return (label, pill_class, detail) indicating whether official test results are confirmatory or exploratory."""
    if subset in ("FD002", "FD004"):
        return (
            "CONFIRMATORY",
            "green",
            f"{subset} Phase 1 v1 baseline evaluated once under frozen config; test set viewed twice after Part 3 exploratory v2",
        )
    return ("EXPLORATORY", "cyan", f"{subset} test set viewed repeatedly during initial development")


def page_header(title: str, subtitle: str, subset: str | None = None) -> None:
    st.markdown(f'<div class="page-head"><h1>{_esc(title)}</h1><p>{_esc(subtitle)}</p></div>', unsafe_allow_html=True)
    active_subset = subset or st.session_state.get("subset") or "FD001"
    status_label, status_color, status_detail = subset_evidence_status(str(active_subset))
    banner_html = (
        '<div style="background: #1C1F26; border: 1px solid #2E333D; border-left: 4px solid #FBBF24; '
        'border-radius: 10px; padding: 10px 14px; margin-bottom: 14px;">'
        '<div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;">'
        '<span style="color: #E6E8EC; font-size: 0.88rem; line-height: 1.45;">'
        '<b style="color: #FBBF24;">SIMULATED DATA &amp; PROXY BENCHMARK:</b> NASA C-MAPSS thermo-dynamical turbofan simulation '
        '— research / decision-support prototype, <b>not</b> a certified maintenance system.'
        '</span>'
        f'<span class="pill {_esc(status_color)}">{_esc(active_subset)}: {_esc(status_label)}</span>'
        '</div>'
        f'<div style="color: #9AA3B2; font-size: 0.78rem; margin-top: 4px;">'
        f'Test-set status for <b>{_esc(active_subset)}</b>: {_esc(status_detail)}.'
        '</div></div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    """A rounded card; `body` is trusted HTML written in this file, never text from a user or a file."""
    st.markdown(f'<div class="card"><h4>{_esc(title)}</h4>{body}</div>', unsafe_allow_html=True)


def section(label: str) -> None:
    st.markdown(f'<div class="section-label">{_esc(label)}</div>', unsafe_allow_html=True)


def pills(*items: tuple[str, str]) -> None:
    """Small coloured labels: (text, colour name)."""
    st.markdown("".join(f'<span class="pill {_esc(color)}">{_esc(text)}</span>' for text, color in items), unsafe_allow_html=True)


def empty_state(title: str, body: str, command: str | None = None) -> None:
    """A helpful 'nothing to show yet' message that says what to do next."""
    card(title, f"<p>{_esc(body)}</p>")
    if command:
        st.code(command, language="bash")


def flow_chips() -> str:
    parts = []
    for index, name in enumerate(WORKFLOW, start=1):
        parts.append(f'<span class="step"><b>{index}</b>{_esc(name)}</span>')
    return '<div class="flow">' + '<span class="arrow">&#10140;</span>'.join(parts) + "</div>"


def unit_banner(unit: str) -> None:
    kind = "pink" if unit == "test_last_window" else "amber" if unit.startswith("val") else "purple"
    pills((UNIT_LABELS[unit], kind))
    st.caption(f"`{unit}`: {UNIT_NOTES[unit]}")


# ---------------------------------------------------------------- global controls (sidebar, below the navigation)
def global_controls(cfg: dict) -> dict:
    """Subset and model menus. Returns the context every page uses; model is None when nothing is trained."""
    st.sidebar.markdown('<div class="section-label">Global controls</div>', unsafe_allow_html=True)
    subsets = list(config.VALID_SUBSETS)
    subset = st.sidebar.selectbox("Subset", subsets, index=subsets.index(cfg["subset"]), key="subset",
                                  help="C-MAPSS subset. Models and results exist only for subsets that were trained.")
    models = predict.list_available_models(subset)
    default, reason, model = None, None, None
    if models:
        try:
            default, reason = predict.best_model_name(subset), predict.default_model_reason(subset)
        except (ValueError, FileNotFoundError):
            default, reason = None, None
        fallback_idx = models.index("xgboost") if "xgboost" in models else 0
        model = st.sidebar.selectbox("Model", models, index=models.index(default) if default in models else fallback_idx,
                                     key=f"model_{subset}", help="Only trained models are listed. Reference models are not ranked.")
        if reason:
            st.sidebar.caption(f"{reason} {DEFAULT_RULE_NOTE}")
        if default and default not in models:
            st.sidebar.caption(
                f"Note: predeclared default `{default}` is omitted from this compact archive; "
                f"run `python scripts/run_pipeline.py --subset {subset}` locally to rebuild it."
            )
    else:
        st.sidebar.caption(f"No trained model for {subset}.")
    st.sidebar.caption(DISCLAIMER)
    return {"subset": subset, "models": models, "model": model, "default": default, "reason": reason, "cfg": cfg}


# ================================================================ 1. Overview
def _default_test_row(comparison: pd.DataFrame | None, model: str | None):
    if comparison is None or model is None:
        return None
    rows = unit_table(comparison, "test_last_window", "A")
    rows = rows[rows["model"] == model]
    return None if rows.empty else rows.iloc[0]


def dual_selection_info(comparison: pd.DataFrame | None, default: str | None) -> dict | None:
    """Return both the predeclared rule choice and the lowest official-test RMSE model."""
    if comparison is None or default is None:
        return None
    test = unit_table(comparison, "test_last_window", "A")
    test = test[test["model"] != "dummy_mean"]
    if test.empty or default not in set(test["model"]):
        return None
    best = test.sort_values("rmse").iloc[0]
    default_row = test[test["model"] == default].iloc[0]
    return {
        "predeclared_model": default,
        "predeclared_rmse": float(default_row["rmse"]),
        "lowest_test_model": str(best["model"]),
        "lowest_test_rmse": float(best["rmse"]),
        "differs": bool(best["model"] != default),
    }


def render_dual_selection_note(comparison: pd.DataFrame | None, default: str | None, subset: str) -> None:
    """Display BOTH the predeclared choice and the lowest-test-RMSE model so differences are never hidden."""
    info = dual_selection_info(comparison, default)
    if info is None:
        return
    diff_badge = '<span class="pill amber">Choices differ</span>' if info["differs"] else '<span class="pill green">Choices agree</span>'
    note_text = (
        "The predeclared rule (src/selection.py) chooses on validation cuts + CV fold std BEFORE seeing test data; "
        "because validation pools are small, the predeclared choice and lowest-test-RMSE model can differ."
        if info["differs"]
        else "On this subset, the predeclared rule choice and lowest official-test RMSE model agree."
    )
    body = (
        f"<div style='margin-bottom: 6px;'>{diff_badge}</div>"
        f"<p><b>Predeclared Choice ({_esc(subset)}):</b> <code>{_esc(info['predeclared_model'])}</code> "
        f"(Test RMSE: <b>{info['predeclared_rmse']:.2f}</b> cycles)</p>"
        f"<p><b>Lowest Official-Test RMSE Model ({_esc(subset)}):</b> <code>{_esc(info['lowest_test_model'])}</code> "
        f"(Test RMSE: <b>{info['lowest_test_rmse']:.2f}</b> cycles)</p>"
        f"<p style='color: #9AA3B2; font-size: 0.84rem;'>{_esc(note_text)}</p>"
    )
    card("Model selection transparency (Predeclared vs Lowest-Test-RMSE)", body)


def selection_note(comparison: pd.DataFrame | None, default: str | None) -> str | None:
    """Explain, when it applies, that another model has a lower OFFICIAL-TEST RMSE than the rule's default."""
    if comparison is None or default is None:
        return None
    test = unit_table(comparison, "test_last_window", "A")
    test = test[test["model"] != "dummy_mean"]
    if test.empty or default not in set(test["model"]):
        return None
    best = test.sort_values("rmse").iloc[0]
    if best["model"] == default:
        return None
    return (f"{best['model']} has the lowest official-test RMSE, yet {default} is the default. That is expected: the default "
            "is fixed by a predeclared rule on validation and cross-validation results (lowest validation-cut RMSE, "
            "then the simplest model within a tolerance). The test set is small and used only for reporting; it is never used "
            "to choose a model.")


def key_findings(ctx: dict, comparison: pd.DataFrame | None) -> list[str]:
    """Plain-language findings built from the saved results. Each sentence is skipped if its source is missing."""
    findings: list[str] = []
    default = ctx["default"]
    if comparison is not None:
        test = unit_table(comparison, "test_last_window", "A").set_index("model")
        if "dummy_mean" in test.index:
            others = test.drop(index="dummy_mean")
            if len(others) and bool((others["rmse"] < test.loc["dummy_mean", "rmse"]).all()):
                findings.append(f"Every trained model beats the dummy_mean reference on official-test RMSE "
                                f"(reference {test.loc['dummy_mean', 'rmse']:.1f} cycles; models "
                                f"{others['rmse'].min():.1f} to {others['rmse'].max():.1f}).")
    if default:
        errors, _ = _safely(_cached_errors, ctx["subset"], default, "test_last_window", reports_signature(ctx["subset"]))
        if errors is not None and not errors.empty:
            overall = errors[errors["section"] == "overall"]
            near = errors[errors["section"] == "near_failure"]
            if not overall.empty:
                row = overall.iloc[0]
                findings.append(f"On the official test, {default} predicts late for {row['frac_late'] * 100:.0f}% of engines "
                                f"and early for {row['frac_early'] * 100:.0f}% (late is the risky direction).")
            if not near.empty:
                row = near.iloc[0]
                findings.append(f"Within 30 cycles of failure ({int(row['n_samples'])} test engines) the typical error of "
                                f"{default} is {row['mae']:.1f} cycles; the average signed error is {row['mean_error']:+.1f}.")
    return findings


def page_overview(ctx: dict) -> None:
    subset, default = ctx["subset"], ctx["default"]
    page_header("Aero-engine remaining useful life", "Predictive-maintenance analytics on NASA C-MAPSS turbofan data", subset=subset)
    st.markdown(
        '<div class="hero"><div class="eyebrow">INT395 Supervised Learning &middot; SIH26054</div>'
        "<h2>How many operating cycles does this engine have left?</h2>"
        "<p><b>Remaining useful life (RUL)</b> is the number of operating cycles an engine can still run before it fails. "
        "This project learns to estimate it from the sensor history of an engine: a supervised regression problem on "
        "<b>simulated</b> run-to-failure data.</p>"
        "<p>Models: Ridge, Random Forest and XGBoost, with a <i>dummy_mean</i> reference that only predicts the training "
        "average.</p></div>", unsafe_allow_html=True)

    comparison, error = comparison_for(subset)
    if error:
        st.error(error)
    row = _default_test_row(comparison, default)
    section(f"Verified performance, {subset}")
    if row is None:
        empty_state("No saved evaluation results yet",
                    f"There is no saved model comparison for {subset}. Train and evaluate first; this page then fills itself.",
                    "python scripts/run_pipeline.py")
    else:
        columns = st.columns(5)
        columns[0].metric("Default model", default.replace("_", " "), help=ctx["reason"])
        columns[1].metric("Test RMSE (cycles)", f"{row['rmse']:.2f}", help="Root mean squared error, official test, protocol A.")
        columns[2].metric("Test MAE (cycles)", f"{row['mae']:.2f}", help="Mean absolute error, official test, protocol A.")
        columns[3].metric("Test R²", f"{row['r2']:.3f}", help="Share of the variance in RUL that the model explains.")
        columns[4].metric("Mean NASA score", f"{row['nasa_score_mean']:.2f}",
                          help="Asymmetric score per engine; late predictions cost more. Lower is better.")
        st.caption(f"Official test, protocol A, last window of each of {int(row['n_samples'])} engines. Read from the saved "
                   "report; never used to choose the model (v1 predeclared baseline).")
        render_dual_selection_note(comparison, default, subset)

    left, right = st.columns([3, 2])
    with left:
        section("Workflow")
        st.markdown(flow_chips(), unsafe_allow_html=True)
        if ctx["reason"]:
            card("Why this default model", f"<p>{_esc(ctx['reason'])}</p><p>{_esc(DEFAULT_RULE_NOTE)}</p>")
        findings = key_findings(ctx, comparison)
        if findings:
            card("Key findings from the saved results", "<ul>" + "".join(f"<li>{_esc(f)}</li>" for f in findings) + "</ul>")
    with right:
        conditions, faults = SUBSET_FACTS[subset]
        counts, _ = _safely(_cached_counts, subset, file_signature(train_file(subset)))
        body = f"<p>NASA C-MAPSS {_esc(subset)}: operating conditions {_esc(conditions)}; fault modes {_esc(faults)}.</p>"
        if counts:
            body += f"<p>{counts['engines']} training engines, {counts['rows']:,} sensor records, 21 sensors, 3 operating settings.</p>"
        else:
            body += f"<p>The training file for {_esc(subset)} is not in data/raw (see DATASET_SETUP.md).</p>"
        card("Dataset", body)
        rows = []
        for name in config.VALID_SUBSETS:
            trained = predict.list_available_models(name)
            rows.append({"subset": name, "training data": "yes" if train_file(name).is_file() else "missing",
                         "trained models": ", ".join(trained) if trained else "none"})
        section("Availability by subset")
        show_table(pd.DataFrame(rows))
    if "predict" in PAGES:
        st.page_link(PAGES["predict"], label="Predict the RUL of an engine", icon=":material/arrow_forward:")


# ================================================================ 2. Predict RUL
def _input_signature(source, entry) -> str:
    """A short fingerprint of the chosen input, so a changed file or sample invalidates the shown prediction."""
    if isinstance(source, Path):
        stat = source.stat()
        return f"{source.name}:{stat.st_mtime_ns}:{stat.st_size}"
    content = source.getvalue() if hasattr(source, "getvalue") else b""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return f"{getattr(source, 'name', 'upload')}:{hashlib.sha256(content).hexdigest()[:16]}"


def _choose_engine(subset: str):
    """The input panel: an upload or a bundled sample. Returns (source, manifest entry or None), or None."""
    samples = list_samples(subset)
    options = ["Upload a CSV file"] + (["Bundled sample"] if samples else [])
    mode = st.radio("Engine data", options, horizontal=True, key="engine_source")
    if mode == "Bundled sample":
        item = st.selectbox("Sample", samples, format_func=lambda s: s["label"], key="sample_choice")
        return item["file"], item["entry"]
    upload = st.file_uploader("One engine, 26 columns (unit_id, cycle, 3 settings, 21 sensors)", type=["csv", "txt"],
                              key="engine_upload", help="Comma, semicolon or space separated. A header row is optional; "
                              "named columns may be in any order.")
    if not samples:
        st.caption("No bundled samples yet: `python scripts/make_samples.py` creates some.")
    return (upload, None) if upload is not None else None


def _show_sample_context(entry: dict | None) -> None:
    """The labels the spec asks for: a banner for synthetic samples, the true RUL (demo only) for official test ones."""
    if entry is None:
        return
    if entry.get("source") == "synthetic":
        st.warning(SYNTHETIC_NOTE, icon=":material/science:")
    elif entry.get("source") == "official_test":
        with st.expander(TEST_EXPANDER):
            st.write(f"True RUL (uncapped): **{entry.get('rul_true_uncapped', 'unknown')}** cycles. "
                     f"Capped at {entry.get('rul_cap', 'the cap')}: **{entry.get('rul_true_capped', 'unknown')}**. "
                     f"Note: {entry.get('note', 'demo only')}. This is a single engine, so it says nothing about accuracy.")


def _input_label(entry: dict | None) -> str:
    if entry is None:
        return "uploaded file"
    return "synthetic sample" if entry.get("source") == "synthetic" else \
        "official test sample (demo only)" if entry.get("source") == "official_test" else "sample file"


def _run_prediction(artifact: dict, engine: pd.DataFrame, cfg: dict) -> dict:
    """The one inference call of the page: src.predict only."""
    return {"latest": predict.predict_latest(artifact, engine, cfg["health_thresholds"]),
            "curve": predict.predict_engine(artifact, engine)}


def _render_explainability_panel(subset: str, model_name: str) -> None:
    """Render validation permutation importance and PHM08 physical interpretation panel."""
    section("Explainability & Sensor Attribution")
    imp_df = predict.get_sensor_importance(subset, model_name)
    if imp_df is None or imp_df.empty:
        st.info(f"No saved validation permutation importance table for {subset} ({model_name}). Run `python scripts/explainability_study.py` to generate it.")
        return

    top = imp_df.head(10).copy()
    left, right = st.columns([3, 2])
    with left:
        labels = [f"{s} ({str(desc).split(':')[0]})" for s, desc in zip(top["sensor"], top["phm08_description"])]
        show_figure(bar_horizontal(
            labels[::-1],
            top["importance_mean"].to_numpy()[::-1],
            f"Top sensor drivers — {subset} ({model_name.replace('_', ' ')})",
            "Validation permutation ΔRMSE (cycles)",
            colors=[CYAN] * len(top),
        ))
    with right:
        display_df = top[["rank", "sensor", "phm08_description", "importance_mean"]].rename(columns={
            "rank": "Rank", "sensor": "Sensor", "phm08_description": "PHM08 Parameter", "importance_mean": "ΔRMSE (cycles)"
        })
        show_table(display_df.round(2))
    st.caption(
        "Computed by shuffling sensor feature groups on held-out validation splits only (zero test leakage). "
        "Physical trace (Saxena et al., PHM08 Section VI.C.4 & Table 2): core gas-path sensors such as Ps30 (sensor_11), "
        "T50 (sensor_4), Nc (sensor_9), and phi (sensor_12) respond directly to HPC flow/efficiency degradation and EGT rise."
    )


def _render_prediction(artifact: dict, engine: pd.DataFrame, result: dict, cfg: dict, label: str) -> None:
    cap, latest, curve = artifact["rul_cap"], result["latest"], result["curve"]
    intervals = predict.interval_band_for_prediction(
        artifact["subset"], artifact["model_name"], curve["rul_pred"], rul_cap=cap
    )
    st.success("Prediction complete.", icon=":material/check_circle:")
    first = st.columns(4)
    first[0].metric(f"Predicted RUL at cycle {latest['cycle']}", f"{rul_text(latest['rul_pred'], cap)} cycles")
    first[1].metric("Latest observed cycle", f"{int(engine['cycle'].max())}")
    first[2].metric("Selected model", artifact["model_name"].replace("_", " "))
    first[3].metric("Engine", f"{int(engine['unit_id'].iloc[0])}")
    second = st.columns([1, 1, 2])
    with second[0].container(border=True):
        st.caption("HEALTH STATUS")
        st.markdown(health_markdown(latest["health"]))
        st.caption(f"Critical: RUL <= {cfg['health_thresholds']['critical']}, Warning: RUL <= {cfg['health_thresholds']['warning']}")
    second[1].metric("Observations used", f"{len(engine)}")
    with second[2].container(border=True):
        st.caption("INTERPRETATION")
        st.write(interpretation(latest["rul_pred"], cap, latest["health"], cfg["health_thresholds"]))

    if intervals:
        lo80_val, hi80_val = float(intervals["lo80"][-1]), float(intervals["hi80"][-1])
        lo90_val, hi90_val = float(intervals["lo90"][-1]), float(intervals["hi90"][-1])
        with st.container(border=True):
            st.markdown("##### Split-Conformal Prediction Intervals (Trust & Coverage Caveat)")
            ic1, ic2 = st.columns([1, 2])
            with ic1:
                st.markdown(
                    f"**80% Interval:** `[{lo80_val:.1f}, {hi80_val:.1f}]` cycles (width `{hi80_val - lo80_val:.1f}`)  \n"
                    f"**90% Interval:** `[{lo90_val:.1f}, {hi90_val:.1f}]` cycles (width `{hi90_val - lo90_val:.1f}`)"
                )
            with ic2:
                st.caption(
                    "**Coverage Caveat:** Intervals are calibrated strictly from training-side CV out-of-fold cuts "
                    "(never test data), clipped to [0, cap], and cover **capped RUL only (cap 125)**. Empirical coverage falls to "
                    "**0%** when uncapped true RUL exceeds the cap (RUL > 125) and degrades on multi-condition subsets (FD002/FD004) "
                    "due to regime variance."
                )

    st.caption(f"Predictions are capped at {cap:g} cycles: a prediction of {cap:g} means {cap:g} or more.")
    if latest["short_history"]:
        st.warning(f"Only {len(engine)} cycles were supplied but the model looks at {artifact['window_size']}: "
                   "the window was padded by repeating the first cycle, so this prediction is less reliable.")

    section("Degradation curve")
    show_figure(degradation_curve(
        curve["cycle"], curve["rul_pred"], cap, cfg["health_thresholds"],
        lo80=intervals.get("lo80"), hi80=intervals.get("hi80"),
        lo90=intervals.get("lo90"), hi90=intervals.get("hi90"),
    ))
    st.caption("Predicted RUL at every uploaded cycle with 80% and 90% conformal interval bands. Each point uses causal windows.")

    _render_explainability_panel(artifact["subset"], artifact["model_name"])

    section("Sensor trends")
    options = sensor_options(artifact, engine)
    chosen = st.multiselect("Sensors to show (the sensors this model uses)", options, default=options[:DEFAULT_SENSORS_SHOWN],
                            key="sensor_pick")
    if chosen:
        show_figure(sensor_small_multiples(engine, chosen))
    else:
        st.caption("Pick at least one sensor to see its trend.")

    table = curve.round(2).rename(columns={"rul_raw": "rul_raw (model output)", "rul_pred": "rul_pred (clipped to the cap)"})
    with st.expander("Prediction table"):
        show_table(table)
    export = curve.round(4).assign(subset=artifact["subset"], model=artifact["model_name"],
                                   unit_id=int(engine["unit_id"].iloc[0]), input_source=label)
    st.download_button("Download predictions (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name=f"rul_predictions_{artifact['subset']}_{artifact['model_name']}_engine{int(engine['unit_id'].iloc[0])}.csv",
                       mime="text/csv")
    st.caption(f"Model: {artifact['model_name']} trained on {artifact['subset']}, window {artifact['window_size']} cycles, "
               f"RUL cap {cap:g}.")


def page_predict(ctx: dict) -> None:
    page_header("Predict RUL", "Estimate the remaining useful life of one engine from its sensor history", subset=ctx["subset"])
    artifact, error = artifact_for(ctx)
    if artifact is None:
        if ctx["model"] is None:
            st.info(error)
        else:
            st.error(error)
        return
    cfg = ctx["cfg"]
    pills((f"subset {ctx['subset']}", "cyan"), (f"model {ctx['model']}", "purple"),
          ("default model" if ctx["model"] == ctx["default"] else "not the default model", "green" if ctx["model"] == ctx["default"] else "amber"))
    st.caption("Subset and model are chosen in the sidebar (global controls).")

    section("1. Provide one engine")
    picked = _choose_engine(ctx["subset"])
    if picked is None:
        st.info("Upload one engine's CSV file, or pick a bundled sample, to enable the prediction.")
        st.button("Predict RUL", type="primary", disabled=True)
        return
    source, entry = picked
    try:
        engine = predict.read_engine_csv(source)
    except (ValueError, FileNotFoundError) as problem:  # a clear message, never a traceback
        st.error(str(problem))
        st.button("Predict RUL", type="primary", disabled=True)
        return
    _show_sample_context(entry)
    st.caption(f"Valid engine: id {int(engine['unit_id'].iloc[0])}, {len(engine)} cycles read.")

    path = config.MODELS_DIR / ctx["subset"] / f"{ctx['model']}.joblib"
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    signature = (ctx["subset"], ctx["model"], _input_signature(source, entry), mtime_ns,
                 json.dumps(cfg["health_thresholds"], sort_keys=True))
    section("2. Predict")
    if st.button("Predict RUL", type="primary"):
        with st.spinner("Running the saved model ..."):
            try:
                st.session_state["prediction"] = {"signature": signature, **_run_prediction(artifact, engine, cfg)}
            except (ValueError, ImportError) as problem:
                st.session_state["prediction"] = None
                st.error(str(problem))
    result = st.session_state.get("prediction")
    if not result:
        st.info("Press **Predict RUL** to run the saved model on this engine.")
        return
    if result["signature"] != signature:  # inputs, model or thresholds changed since: never show the old answer
        st.info("The inputs changed since the last prediction. Press **Predict RUL** to update the result.")
        return
    _render_prediction(artifact, engine, result, cfg, _input_label(entry))


# ================================================================ 3. Dataset Explorer
def _need_training(ctx: dict):
    frame, error = training_for(ctx)
    if frame is None:
        empty_state(f"Training data for {ctx['subset']} is not available", error or "", "python scripts/check_data.py")
    return frame


def page_dataset(ctx: dict) -> None:
    page_header("Dataset Explorer", "The real NASA C-MAPSS training data (the official test files are never opened here)", subset=ctx["subset"])
    subset = ctx["subset"]
    rows = []
    for name in config.VALID_SUBSETS:
        counts, _ = _safely(_cached_counts, name, file_signature(train_file(name)))
        conditions, faults = SUBSET_FACTS[name]
        rows.append({"subset": name, "training engines": counts["engines"] if counts else None,
                     "training observations": counts["rows"] if counts else None, "operating conditions": conditions,
                     "fault modes": faults, "file": "found" if counts else "missing"})
    section("Available subsets")
    show_table(pd.DataFrame(rows))
    frame = _need_training(ctx)
    if frame is None:
        return
    summary = dataset_summary(frame)
    section(f"{subset} at a glance")
    first = st.columns(5)
    first[0].metric("Training engines", f"{summary['engines']}")
    first[1].metric("Observations", f"{summary['rows']:,}")
    first[2].metric("Sensor features", f"{summary['sensors']}")
    first[3].metric("Operating settings", f"{summary['settings']}")
    first[4].metric("Missing values", f"{summary['missing']}")
    second = st.columns(4)
    second[0].metric("Duplicate rows", f"{summary['duplicate_rows']}")
    second[1].metric("Shortest life (cycles)", f"{summary['life_min']}")
    second[2].metric("Median life (cycles)", f"{summary['life_median']:.0f}")
    second[3].metric("Longest life (cycles)", f"{summary['life_max']}")
    st.caption("Each row is one engine in one operating cycle: unit_id, cycle, 3 operating settings and 21 sensor "
               "measurements (26 columns). Training engines run until failure.")

    view = st.radio("View", ["Schema", "Engine statistics", "Data preview"], horizontal=True, key="dataset_view",
                    label_visibility="collapsed")
    if view == "Schema":
        show_table(schema_table(frame).round(4))
        st.caption("Columns follow the C-MAPSS layout. Some sensors never change within an operating condition and "
                   "carry no information; the preprocessing section shows which ones the saved model dropped.")
    elif view == "Engine statistics":
        stats = engine_stats(frame)
        show_table(stats.round(3))
        show_figure(histogram(stats["lifetime_cycles"], "Engine lifetime (cycles to failure)", "lifetime (cycles)",
                                     marker=float(stats["lifetime_cycles"].median()), marker_label="median"))
    else:
        engines = sorted(frame["unit_id"].unique().tolist())
        chosen = st.selectbox("Engine", ["all engines"] + engines, key="dataset_engine")
        part = frame if chosen == "all engines" else frame[frame["unit_id"] == chosen]
        limit = len(part)
        if len(part) > 10:
            limit = st.slider("Rows to show", 10, int(min(len(part), 2000)), int(min(100, len(part))), key="dataset_rows")
        show_table(part.head(limit).round(4))
        st.caption(f"Showing {min(limit, len(part))} of {len(part):,} rows. The rul and rul_uncapped columns are "
                   "labels computed from the training trajectories; they are never used as features.")


# ================================================================ 4. Exploratory Data Analysis
EDA_VIEWS = ["RUL", "Lifetimes", "Sensor trends", "Correlation", "Operating settings", "Sensor distributions",
             "Compare engines", "Sensors vs RUL"]


def page_eda(ctx: dict) -> None:
    page_header("Exploratory Data Analysis", "What the training data looks like before any modelling", subset=ctx["subset"])
    frame = _need_training(ctx)
    if frame is None:
        return
    cap = float(ctx["cfg"]["rul_cap"])
    varying = varying_sensors(frame)
    view = st.radio("View", EDA_VIEWS, horizontal=True, key="eda_view", label_visibility="collapsed")

    if view == "RUL":
        left, right = st.columns(2)
        with left:
            show_figure(histogram(frame["rul_uncapped"], "True RUL of every record (uncapped)", "RUL (cycles)", accent(1)))
        with right:
            show_figure(histogram(frame["rul"], f"Training label: RUL capped at {cap:g}", "RUL (cycles)", accent(0),
                                         marker=cap, marker_label=f"cap {cap:g}"))
        st.caption("Early in an engine's life the sensors show no wear, so the training label is capped: the tall bar at the "
                   "cap holds every record whose true RUL is at least the cap. The trade-off: a model can never predict above it.")
        engine_ids = sorted(frame["unit_id"].unique().tolist())
        pick = st.selectbox("Example engine", engine_ids, key="eda_cap_engine")
        one = frame[frame["unit_id"] == pick]
        show_figure(rul_cap_illustration(one["cycle"], one["rul_uncapped"], one["rul"], cap, pick))
    elif view == "Lifetimes":
        life = frame.groupby("unit_id")["cycle"].max()
        show_figure(histogram(life, "Engine lifetime distribution", "lifetime (cycles)", marker=float(life.median()),
                                     marker_label=f"median {life.median():.0f}", width=7.2))
        st.caption(f"{len(life)} engines; shortest {int(life.min())}, longest {int(life.max())} cycles. Engines wear out at "
                   "different speeds, which is why the model must read the sensor trend, not just the cycle number.")
    elif view == "Sensor trends":
        engine_ids = sorted(frame["unit_id"].unique().tolist())
        pick = st.selectbox("Engine", engine_ids, key="eda_trend_engine")
        chosen = st.multiselect("Sensors", varying, default=varying[:4], key="eda_trend_sensors")
        window = st.slider("Smoothing (rolling mean over N cycles; 1 = raw values)", 1, 30, 10, key="eda_trend_smooth")
        if chosen:
            one = smoothed(frame[frame["unit_id"] == pick], chosen, window)
            show_figure(sensor_small_multiples(one, chosen))
        st.caption("Sensor values over the life of one training engine. Smoothing is for display only. Sensors that drift steadily carry the degradation signal.")
    elif view == "Correlation":
        if len(varying) < 2:
            st.info("Fewer than two sensors vary, so there is nothing to correlate.")
        else:
            left, right = st.columns([3, 2])
            with left:
                show_figure(correlation_heatmap(frame[varying].corr()))
            with right:
                card("How to read it", "<p>Each square is the Pearson correlation between two sensors (constant sensors are left out). "
                     "Red means they rise together, blue means one rises while the other falls.</p>"
                     "<p>Strongly correlated groups carry overlapping information, which is why the models use window statistics of "
                     "many sensors rather than relying on any single one.</p>")
    elif view == "Operating settings":
        columns = st.columns(3)
        for index, name in enumerate(SETTING_COLS):
            with columns[index]:
                show_figure(histogram(frame[name], name.replace("_", " "), "value", accent(index + 2), bins=25))
        st.caption("FD001 and FD003 run at one operating condition, so the settings barely vary; FD002 and FD004 mix six "
                   "conditions, which is why the preprocessing clusters them.")
    elif view == "Sensor distributions":
        sensor = st.selectbox("Sensor", varying, key="eda_dist_sensor")
        show_figure(histogram(frame[sensor], f"Distribution of {sensor}", "value", accent(3)))
    elif view == "Compare engines":
        engine_ids = sorted(frame["unit_id"].unique().tolist())
        picks = st.multiselect("Engines", engine_ids, default=engine_ids[:5], max_selections=8, key="eda_compare_engines")
        sensor = st.selectbox("Sensor", varying, key="eda_compare_sensor")
        align = st.radio("Align by", ["Cycle", "Cycles before failure"], horizontal=True, key="eda_compare_align")
        window = st.slider("Smoothing (rolling mean over N cycles; 1 = raw values)", 1, 30, 10, key="eda_compare_smooth")
        if picks:
            part = smoothed(frame[frame["unit_id"].isin(picks)], [sensor], window)
            x = "cycle" if align == "Cycle" else "rul_uncapped"
            figure = multi_line(part, x, sensor, "unit_id", f"{sensor} for the chosen engines", sensor)
            if align != "Cycle":
                figure.axes[0].invert_xaxis()
                figure.axes[0].set_xlabel("cycles before failure (0 = failure)")
            show_figure(figure)
    else:
        corr = sensor_rul_correlation(frame)
        show_figure(bar_horizontal(list(corr.index), corr.to_numpy(), f"Correlation of each sensor with the capped RUL ({ctx['subset']})",
                                          "Pearson correlation"))
        sensor = st.selectbox("Sensor to plot against RUL", list(corr.index), key="eda_rul_sensor")
        sample = frame.sample(min(4000, len(frame)), random_state=ctx["cfg"]["seed"])
        show_figure(scatter_pair(sample["rul"], sample[sensor], f"{sensor} against RUL", "RUL (capped)", sensor,
                                        color_by_error=False, diagonal=False, width=7.2, height=3.6))
        st.caption("A strong correlation means the sensor changes as the engine nears failure. Descriptive only: the models use window statistics of the sensors, not single values.")

    figures = saved_figures(ctx["subset"])
    if figures:
        with st.expander(f"Saved report figures ({len(figures)} drawn by src/visualize.py)"):
            pick = st.selectbox("Figure", figures, format_func=lambda p: p.name, key="eda_saved_figure")
            st.image(str(pick))


# ================================================================ 5. Preprocessing & Features
def _step_cards(cfg: dict, subset: str) -> None:
    clusters = cfg["condition_clusters"][subset]
    steps = [
        ("1 &middot; RUL label and cap",
         f"<p>RUL = last cycle of the engine minus the current cycle, then capped at <b>{cfg['rul_cap']:g}</b>. Early life shows "
         "no wear in the sensors, so the label is flattened there. The model can never predict above the cap.</p>"),
        ("2 &middot; Operating conditions",
         f"<p>The 3 operating settings are scaled and clustered with KMeans into <b>{clusters}</b> condition cluster(s) for {_esc(subset)}. "
         "Each sensor is then standardised <i>within its own cluster</i>, so a change of altitude or speed is not mistaken for wear.</p>"),
        ("3 &middot; Constant sensors",
         f"<p>A sensor is dropped when even its most variable cluster has a standard deviation below {cfg['constant_std_threshold']:g}. "
         "Statistics are learned from training engines only and reused unchanged on new data.</p>"),
        ("4 &middot; Causal sliding windows",
         f"<p>A window is the last <b>{cfg['window_size']}</b> cycles of one engine. It never looks at future cycles. At the start of an "
         "engine, where fewer cycles exist, the first cycle is repeated to fill the window (left-edge padding).</p>"),
        ("5 &middot; Window statistics",
         "<p>Each sensor in a window is summarised by 6 numbers: mean, standard deviation, minimum, maximum, slope (a least-squares "
         "trend) and last value. unit_id, cycle and RUL are never features.</p>"),
        ("6 &middot; Honest validation",
         f"<p>Engines, not rows, are split: a validation pool ({cfg['val_fraction'] * 100:.0f}% of training engines) is held out, and "
         f"GroupKFold cross-validation ({cfg['cv_folds']} folds) runs on the rest. Each fold fits a fresh preprocessor on its own training engines.</p>"),
    ]
    for start in range(0, len(steps), 2):
        columns = st.columns(2)
        for column, (title, body) in zip(columns, steps[start:start + 2]):
            with column:
                st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def page_preprocessing(ctx: dict) -> None:
    page_header("Preprocessing & Features", "What the pipeline does to the raw sensors before a model sees them", subset=ctx["subset"])
    cfg, subset = ctx["cfg"], ctx["subset"]
    st.markdown(flow_chips(), unsafe_allow_html=True)
    _step_cards(cfg, subset)

    section("From the saved model")
    artifact, error = artifact_for(ctx)
    if artifact is None:
        st.info(error)
    else:
        facts = artifact_facts(artifact)
        columns = st.columns(5)
        columns[0].metric("Sensors kept", f"{len(facts['kept'])} of 21")
        columns[1].metric("Window (cycles)", f"{facts['window_size']}")
        columns[2].metric("Features per window", f"{facts['n_features']}" if facts["n_features"] else "n/a")
        columns[3].metric("Condition clusters", f"{facts['n_clusters']}")
        columns[4].metric("RUL cap", f"{facts['rul_cap']:g}")
        st.markdown("**Kept sensors:** " + ", ".join(facts["kept"]))
        st.markdown("**Dropped as constant:** " + (", ".join(facts["dropped"]) or "none"))
        if facts["stats"]:
            st.markdown("**Window statistics per sensor:** " + ", ".join(facts["stats"]))
        stats = cluster_stats(artifact)
        cluster_ids = list(stats["mean"].index)
        cluster = st.selectbox("Condition cluster", cluster_ids, key="pre_cluster") if len(cluster_ids) > 1 else cluster_ids[0]
        table = pd.DataFrame({"sensor": stats["mean"].columns, "mean (training engines)": stats["mean"].loc[cluster].to_numpy(),
                              "std (training engines)": stats["std"].loc[cluster].to_numpy()})
        with st.expander("Per-cluster sensor statistics learned from the training engines"):
            show_table(table.round(4))
            st.caption("These saved numbers standardise every new engine. They were learned from training engines only.")

    summary, _ = _safely(cv_summary, subset, ctx["model"]) if ctx["model"] else (None, None)
    if summary and summary.get("cv_cut_rmse_folds"):
        section("Cross-validation folds (engine-level GroupKFold)")
        st.caption(f"{summary.get('n_cv_pool_engines', '?')} engines in the CV pool, {summary.get('n_val_pool_engines', '?')} held out "
                   f"for validation, {summary.get('n_folds', '?')} folds. RMSE per fold for {ctx['model']}:")
        show_figure(fold_chart({"cut RMSE": summary["cv_cut_rmse_folds"], "window RMSE": summary["cv_window_rmse_folds"]},
                                      f"Per-fold RMSE, {ctx['model']}", "RMSE (cycles)"))

    frame, _ = training_for(ctx)
    if frame is not None:
        section("The RUL cap on a real training engine")
        engine_ids = sorted(frame["unit_id"].unique().tolist())
        pick = st.selectbox("Engine", engine_ids, key="pre_cap_engine")
        one = frame[frame["unit_id"] == pick]
        show_figure(rul_cap_illustration(one["cycle"], one["rul_uncapped"], one["rul"], float(cfg["rul_cap"]), pick))


# ================================================================ 6. Model Performance
PERF_VIEWS = ["Selection rule", "Compare models", "Protocol A vs B", "Cross-validation", "Statistical evidence", "Explainability & Coverage"]
METRICS = (("rmse", "RMSE (cycles)", "Root mean squared error: typical error, large misses weigh more. Lower is better."),
           ("mae", "MAE (cycles)", "Mean absolute error: the average size of an error. Lower is better."),
           ("r2", "R²", "Share of RUL variance explained. 1 is perfect; 0 equals predicting the average."),
           ("nasa_score_mean", "Mean NASA score", "Asymmetric score per sample: late predictions are punished more than early ones. Lower is better."))


def _protocol_choice(unit: str) -> str | None:
    if unit != "test_last_window":
        return None
    label = st.radio("Protocol", ["A: primary (capped truth vs clipped predictions)", "B: diagnostic (uncapped truth vs clipped predictions)"],
                     horizontal=True, key="perf_protocol")
    return label[0]


def page_performance(ctx: dict) -> None:
    subset = ctx["subset"]
    page_header("Model Performance", "All numbers are read from the saved evaluation reports; nothing is recomputed here", subset=subset)
    comparison, error = comparison_for(subset)
    if error:
        st.error(error)
        return
    if comparison is None:
        empty_state(f"No saved model comparison for {subset}",
                    "reports/metrics/model_comparison_" + subset + ".csv does not exist. Run the pipeline (or src.train and src.evaluate) first.",
                    "python scripts/run_pipeline.py")
        return
    view = st.radio("View", PERF_VIEWS, horizontal=True, key="perf_view", label_visibility="collapsed")

    if view == "Selection rule":
        ranking, problem = _safely(selection.rank_models, subset, ctx["cfg"])
        if problem:
            st.error(problem)
        elif ranking is None or ranking.empty:
            st.info("No cross-validation summaries were found, so no ranking can be shown.")
        else:
            columns = st.columns(3)
            columns[0].metric("Default model", ctx["default"].replace("_", " ") if ctx["default"] else "none")
            columns[1].metric("Tolerance (cycles)", f"{float(ranking['tolerance'].iloc[0]):.2f}",
                              help="The mean cross-validation standard deviation of the cut RMSE.")
            columns[2].metric("Models within tolerance", f"{int(ranking['within_tolerance_of_best'].sum())}")
            card("The predeclared rule (src/selection.py), fixed before any result existed",
                 "<ul><li>The best model has the lowest <b>validation-cut RMSE</b>.</li>"
                 "<li>The tolerance is the mean of the cross-validation cut-RMSE standard deviations.</li>"
                 "<li>Every model within <i>best + tolerance</i> counts as tied; the <b>simplest</b> of them (ridge, then random forest, "
                 "then xgboost) becomes the default.</li><li>Reference models such as dummy_mean are never ranked.</li></ul>")
            if ctx["reason"]:
                st.info(ctx["reason"], icon=":material/rule:")
            show_figure(selection_chart(ranking))
            show_table(ranking.drop(columns=["tolerance"]).round(3))
            render_dual_selection_note(comparison, ctx["default"], subset)
            st.caption("Validation numbers are optimistic: the same validation cuts drove early stopping and this choice, and "
                       "with a small validation pool they are noisy. The default is a rule outcome, not proof of the best model.")
    elif view == "Compare models":
        unit = st.selectbox("Evaluation unit", list(EVAL_UNITS), format_func=lambda u: f"{u}: {UNIT_LABELS[u]}", key="perf_unit")
        protocol = _protocol_choice(unit)
        unit_banner(unit)
        table = unit_table(comparison, unit, protocol)
        if table.empty:
            st.info("This evaluation unit has no rows in the saved comparison.")
        else:
            st.caption(f"Samples per model: {', '.join(f'{m} {int(n)}' for m, n in zip(table['model'], table['n_samples']))}. "
                       "Rows come from one evaluation unit only; units are never mixed.")
            grid = st.columns(2)
            for index, (column, title, help_text) in enumerate(METRICS):
                with grid[index % 2]:
                    show_figure(grouped_bars(table, column, title, title))
                    st.caption(help_text)
            show_table(table.drop(columns=["eval_unit"]).round(3))
            st.caption("nasa_score_sum grows with the number of samples: compare scores across units with nasa_score_mean only. "
                       "dummy_mean is a reference, written in the corner of each chart rather than drawn as a bar: its error is so large it would flatten the real differences. It is in the table.")
    elif view == "Protocol A vs B":
        unit_banner("test_last_window")
        a = unit_table(comparison, "test_last_window", "A")
        b = unit_table(comparison, "test_last_window", "B")
        if a.empty or b.empty:
            st.info("The saved comparison has no protocol A/B rows for the official test.")
        else:
            card("Two ways to score the same predictions",
                 f"<p><b>Protocol A (primary):</b> the true RUL is capped at {ctx['cfg']['rul_cap']:g} (like the training labels) and compared with the clipped prediction.</p>"
                 "<p><b>Protocol B (diagnostic):</b> the true RUL is left uncapped. It shows what the cap hides: a model can never predict above the cap, "
                 "so engines with a very long true life look worse.</p>")
            left, right = st.columns(2)
            with left:
                show_figure(paired_bars({"Protocol A": a, "Protocol B": b}, "rmse", "RMSE by protocol", "RMSE (cycles)"))
            with right:
                show_figure(paired_bars({"Protocol A": a, "Protocol B": b}, "mae", "MAE by protocol", "MAE (cycles)"))
            merged = a[["model", "rmse", "mae", "nasa_score_mean", "n_true_rul_above_cap"]].merge(
                b[["model", "rmse", "mae", "nasa_score_mean"]], on="model", suffixes=(" (A)", " (B)"))
            show_table(merged.round(3))
            st.caption("n_true_rul_above_cap counts test engines whose true RUL exceeds the cap; Protocol B treats them differently from Protocol A. "
                       "dummy_mean (the reference) is in the table, not in the charts.")
    elif view == "Cross-validation":
        rows, folds = [], {}
        for model in ctx["models"]:
            summary, problem = _safely(cv_summary, subset, model)
            if problem:
                st.error(problem)
            if summary:
                rows.append({"model": model, "cut RMSE mean": summary.get("cv_cut_rmse_mean"), "cut RMSE std": summary.get("cv_cut_rmse_std"),
                             "window RMSE mean": summary.get("cv_window_rmse_mean"), "window RMSE std": summary.get("cv_window_rmse_std"),
                             "val-cut RMSE": summary.get("val_cut_rmse"), "val-window RMSE": summary.get("val_window_rmse")})
                folds[model] = summary
        if not rows:
            st.info("No cross-validation summaries were found.")
        else:
            show_table(pd.DataFrame(rows).round(3))
            pick = st.selectbox("Model", list(folds), index=list(folds).index(ctx["model"]) if ctx["model"] in folds else 0, key="perf_cv_model")
            chosen = folds[pick]
            if chosen.get("cv_cut_rmse_folds"):
                show_figure(fold_chart({"cut RMSE": chosen["cv_cut_rmse_folds"], "window RMSE": chosen["cv_window_rmse_folds"]},
                                              f"Per-fold RMSE, {pick}", "RMSE (cycles)"))
    elif view == "Statistical evidence":
        section("Statistical evidence: multi-seed stability and paired bootstrap")
        seed_path = config.METRICS_DIR / f"seed_study_{subset}.csv"
        boot_path = config.METRICS_DIR / f"paired_bootstrap_{subset}.csv"
        has_seed, has_boot = seed_path.is_file(), boot_path.is_file()
        if not has_seed and not has_boot:
            empty_state(f"Statistical evidence for {subset} is not yet available",
                        f"Neither seed_study_{subset}.csv nor paired_bootstrap_{subset}.csv exists yet in reports/metrics/. Run python scripts/seed_study.py to generate them.",
                        f"python scripts/seed_study.py --subset {subset}")
        else:
            if has_seed:
                st.subheader("Multi-seed evaluation (5 seeds)")
                st.caption("Trained on FD001 across 5 distinct seeds. Evaluated on official test (Protocol A) and validation cut.")
                seed_df = pd.read_csv(seed_path)
                show_table(seed_df.round(3))
            if has_boot:
                st.subheader("Paired bootstrap comparison: Random Forest vs XGBoost")
                st.caption("2,000 engine-level resamples of the 100 official test engines (Protocol A, fixed seed).")
                boot_df = pd.read_csv(boot_path)
                show_table(boot_df.round(4))
                if "ci_lower" in boot_df.columns and "ci_upper" in boot_df.columns:
                    lo, hi = float(boot_df["ci_lower"].iloc[0]), float(boot_df["ci_upper"].iloc[0])
                    if lo <= 0.0 <= hi:
                        st.info(f"The 95% bootstrap confidence interval [{lo:.3f}, {hi:.3f}] includes zero. "
                                "The test data do not separate Random Forest and XGBoost with statistical significance. "
                                "Random Forest is selected solely by the predeclared parsimony rule (tied within CV tolerance, simpler model).",
                                icon=":material/balance:")
            st.caption("Cross-validation runs by engine inside the CV pool only; every fold fits a fresh preprocessor. "
                       "The out-of-fold results are in the Compare models view (cv_oof_cut, cv_oof_window).")
    elif view == "Explainability & Coverage":
        model_pick = ctx["model"] if ctx["model"] else (ctx["default"] or "xgboost")
        _render_explainability_panel(subset, model_pick)

        extra_dir = config.PROJECT_ROOT / "reports" / "extra"
        stab_df = _read_table(extra_dir / "sensor_importance_summary.csv")
        if stab_df is not None and not stab_df.empty:
            sub_stab = stab_df[stab_df["subset"] == subset].sort_values("mean_rank")
            if not sub_stab.empty:
                section(f"Sensor ranking stability across 5 seeds ({subset})")
                show_table(sub_stab.head(10).round(3))
                st.caption("Seeds: 42, 101, 2024, 7, 999 on validation splits. Top-5 frequency = share of seeds where sensor ranks in top 5.")

        cov_df = _read_table(extra_dir / "uncertainty_coverage_study.csv")
        if cov_df is not None and not cov_df.empty:
            sub_cov = cov_df[cov_df["subset"] == subset]
            if not sub_cov.empty:
                section(f"Empirical conformal interval coverage audit ({subset})")
                show_table(sub_cov.round(4))
                st.caption("Calibrated strictly from CV OOF residuals, covering capped RUL only (cap 125). Note 0.0% coverage on uncapped truth > 125 due to piecewise cap truncation.")

        comp_mat = _read_table(extra_dir / "cross_subset_complexity_matrix.csv")
        if comp_mat is not None and not comp_mat.empty:
            section("Cross-subset complexity matrix (Single vs Multi-Condition & Single vs Multi-Fault)")
            show_table(comp_mat[comp_mat["protocol"] == "Protocol A"].round(3))
            st.caption("Protocol A point RMSE differences across subsets have heavily overlapping 95% bootstrap CIs "
                       "(FD001 [10.85, 15.19], FD002 [11.99, 15.02], FD003 [10.67, 16.44], FD004 [13.29, 17.33] for XGBoost) "
                       "and should not be read as isolated causal penalties.")

    with st.expander("Metric definitions"):
        for _, title, text in METRICS:
            st.markdown(f"**{title}**: {text}")
        st.markdown("**NASA score**: with d = predicted RUL - true RUL, a late prediction (d >= 0) costs exp(d/10) - 1 and an early one "
                    "(d < 0) costs exp(-d/13) - 1. The mean divides the sum by the number of samples.")


# ================================================================ 7. Prediction Diagnostics
def page_diagnostics(ctx: dict) -> None:
    subset = ctx["subset"]
    page_header("Prediction Diagnostics", "Where and how the saved models are wrong (saved predictions only)", subset=subset)
    unit = st.selectbox("Evaluation unit", list(EVAL_UNITS), format_func=lambda u: f"{u}: {UNIT_LABELS[u]}", key="diag_unit")
    unit_banner(unit)
    signature = reports_signature(subset)
    available = [m for m in ctx["models"] if _safely(_cached_predictions, subset, m, unit, signature)[0] is not None]
    if not available:
        empty_state(f"No saved predictions for {unit}", f"No prediction report for {unit} exists for {subset}. Run the pipeline first.",
                    "python scripts/run_pipeline.py")
        return
    preferred = ctx["model"] if ctx["model"] in available else available[0]
    model = st.selectbox("Model", available, index=available.index(preferred), key=f"diag_model_{unit}")
    frame, problem = _safely(_cached_predictions, subset, model, unit, signature)
    if problem:
        st.error(problem)
        return
    errors, problem = _safely(_cached_errors, subset, model, unit, signature)
    if problem:
        st.error(problem)

    shares = early_late_shares(frame)
    abs_error = frame["error"].abs()
    columns = st.columns(5)
    columns[0].metric("Samples", f"{len(frame):,}", help=f"{frame['unit_id'].nunique()} engines")
    columns[1].metric("MAE (cycles)", f"{abs_error.mean():.2f}")
    columns[2].metric("RMSE (cycles)", f"{(frame['error'] ** 2).mean() ** 0.5:.2f}")
    columns[3].metric("Mean signed error", f"{frame['error'].mean():+.2f}", help="Positive means predicted late (risky).")
    columns[4].metric("Predicted late", f"{shares['late'] * 100:.0f}%", help="Late = predicted RUL above the true RUL.")
    st.caption("Computed from the saved prediction table for this model and unit. Error = predicted - true; positive means predicted late.")

    truth = "y_true"
    if unit == "test_last_window":
        basis = st.radio("Truth", ["Protocol A: capped", "Protocol B: uncapped"], horizontal=True, key="diag_basis")
        truth = "y_true" if basis.startswith("Protocol A") else "y_true_uncapped"
    left, right = st.columns(2)
    with left:
        show_figure(scatter_pair(frame[truth], frame["y_pred"], "Predicted against true RUL", "true RUL (cycles)", "predicted RUL (cycles)", height=3.5))
    with right:
        series = {"error": (frame["y_pred"] - frame[truth]).to_numpy()}
        show_figure(error_histogram(series, "Residual distribution", height=3.5))
    show_figure(early_late_bar(shares["early"], shares["late"]))
    st.caption("Early predictions are the conservative direction (maintenance sooner than needed). Late predictions are risky: the engine "
               "could fail before the predicted date.")

    if errors is not None and not errors.empty:
        bins = errors[errors["section"] == "bin"]
        near = errors[errors["section"] == "near_failure"]
        worst = errors[errors["section"] == "worst_engine"]
        left, right = st.columns(2)
        with left:
            if not bins.empty:
                show_figure(error_by_bin(bins))
                st.caption("Read from the saved error analysis. Low true RUL means close to failure.")
        with right:
            section("Near failure (true RUL <= 30)")
            if not near.empty:
                row = near.iloc[0]
                n_near = int(row["n_samples"])
                n_total = len(frame)
                inner = st.columns(3)
                inner[0].metric("Samples", f"{n_near} / {n_total:,}", help=f"{n_near / n_total * 100:.1f}% of samples in this unit")
                inner[1].metric("MAE (cycles)", f"{row['mae']:.2f}")
                inner[2].metric("Mean signed error", f"{row['mean_error']:+.2f}")
                st.caption(f"{row['frac_late'] * 100:.0f}% of these near-failure predictions ({n_near}/{n_total}) are late.")
            else:
                st.info("The saved error analysis has no near-failure rows.")
        if not worst.empty:
            section("Worst-performing engines")
            show_figure(bar_horizontal([n.replace("engine_", "engine ") for n in worst["name"]], worst["mean_error"].to_numpy(),
                                              "Largest errors (cyan: predicted early, pink: predicted late)", "signed error (cycles)",
                                              colors=[CYAN if v < 0 else PINK for v in worst["mean_error"]]))
        clusters = errors[errors["section"] == "cluster"]
        if not clusters.empty:
            section("Error by operating-condition cluster")
            show_table(clusters.drop(columns=["section"]).rename(columns={"name": "cluster"}).round(3))
            st.caption("Cluster 0–5 breakdown from training-side splits (FD002/FD004 multi-condition operating regimes).")
    else:
        st.info("No saved error analysis for this model and unit. Run `python -m src.error_analysis` to create it.")

    section("Per-engine errors")
    show_table(per_engine_errors(frame).round(3))

    if unit == "test_last_window":
        section("Protocol A vs B (diagnostic)")
        comparison, _ = comparison_for(subset)
        if comparison is not None:
            both = comparison[(comparison["eval_unit"] == "test_last_window") & (comparison["model"] == model)]
            show_table(both[["protocol", "n_samples", "mae", "rmse", "r2", "nasa_score_mean", "n_true_rul_above_cap"]].round(3))
        show_figure(error_histogram({"Protocol A (capped truth)": (frame["y_pred"] - frame["y_true"]).to_numpy(),
                                            "Protocol B (uncapped truth)": (frame["y_pred"] - frame["y_true_uncapped"]).to_numpy()},
                                           "Residuals under the two protocols"))
        st.caption("Official-test diagnostics describe 100 engines scored once, so they are noisy. The validation and cross-validation "
                   "units (choose them above) are the statistically stronger views, and are labelled as such.")


# ================================================================ 8. Methodology & Limitations
def page_methodology(ctx: dict) -> None:
    page_header("Methodology & Limitations", "How the project works, and what it does not show", subset=ctx["subset"])
    cfg = ctx["cfg"]
    sections = [
        ("The problem", True,
         "<p>Supervised regression: from the sensor history of an engine, predict its remaining useful life in operating cycles. "
         "The target is known for training engines because they run until failure.</p>"),
        ("The data: NASA C-MAPSS (simulated)", False,
         "<p>C-MAPSS is generated by a turbofan simulation, not recorded from engines in service. Four subsets (FD001 to FD004) differ in "
         "operating conditions and fault modes. Each record has an engine id, a cycle, 3 operating settings and 21 sensors. "
         "Results show how a method behaves on a benchmark, not on a real fleet. The project topic may describe a different engine "
         "type (a piston engine); C-MAPSS is a turbofan proxy, so the scope should be confirmed with faculty.</p>"),
        ("The target: RUL and the cap", False,
         f"<p>RUL = last cycle minus the current cycle. The training label is capped at {cfg['rul_cap']:g}, because early-life wear is "
         "invisible in the sensors. Trade-off: the cap hides true long-range RUL, and a model can never predict above it.</p>"),
        ("Preprocessing and features", False,
         f"<p>Operating-condition clustering, within-cluster sensor standardisation, removal of constant sensors, causal sliding windows "
         f"of {cfg['window_size']} cycles with left-edge padding, and six window statistics per sensor. See the Preprocessing & Features page.</p>"),
        ("Models and comparison", False,
         "<p>Ridge regression, Random Forest and XGBoost, plus the dummy_mean reference. Every model is trained and compared on the same "
         "engine-level splits. Hyper-parameters come from config.yaml; no tuning is enabled by default.</p>"),
        ("Leakage prevention", False,
         "<ul><li>Splits are by engine, never by row.</li><li>The preprocessor is fitted on training engines only: once for selection, "
         "a fresh one in every cross-validation fold, and a fresh one for the final model.</li>"
         "<li>Features are causal: a window never contains future cycles.</li>"
         "<li>unit_id, cycle and RUL are never features.</li>"
         "<li>Only src/evaluate.py (and the sample script) may read the official test files; a test scans the source for this. "
         "This dashboard reads training data and saved reports only.</li></ul>"),
        ("Validation-based model selection", False,
         "<p>A predeclared rule, fixed before any result existed: lowest validation-cut RMSE, a tolerance equal to the mean cross-validation "
         "standard deviation, and the simplest model within the tolerance wins. Official test sets are for reporting and never used to choose (FD002/FD004 baseline was Phase 1 confirmatory; v2 later viewed them once as exploratory).</p>"),
        ("Evaluation protocols and units", False,
         "<p><b>Protocol A</b> (primary) compares the capped true RUL with the clipped prediction; <b>Protocol B</b> (diagnostic) uses the uncapped "
         "truth. Evaluation units are never mixed: <code>test_last_window</code>, <code>val_cut</code>, <code>val_window</code>, "
         "<code>cv_oof_cut</code>, <code>cv_oof_window</code>. Compare scores across units with the mean NASA score only.</p>"),
        ("Limitations", True,
         "<ul><li>Simulated data; no claim about real engines or real fleets.</li>"
         "<li>The RUL cap limits what any model can say about a long remaining life.</li>"
         "<li>The truncation points of the official test engines are not documented, so the simulated cut points are an assumption.</li>"
         "<li>The pairing of the RUL file to test engines (row i is the i-th engine) is a community convention.</li>"
         "<li>The official test has 100 engines for FD001: its differences between models are noisy.</li>"
         "<li>Validation numbers are optimistic because the validation cuts also drove early stopping and selection.</li>"
         "<li>This is a research and decision-support prototype, not a certified maintenance system.</li></ul>"),
    ]
    for title, opened, body in sections:
        with st.expander(title, expanded=opened):
            st.markdown(body, unsafe_allow_html=True)


# ================================================================ navigation and entry point
PAGES: dict = {}


def build_navigation(ctx: dict):
    """The left-sidebar navigation (Streamlit's native one: collapsible, active page highlighted)."""
    def bind(function):
        return lambda: function(ctx)

    entries = [("overview", "Overview", ":material/dashboard:", page_overview),
               ("predict", "Predict RUL", ":material/bolt:", page_predict),
               ("dataset", "Dataset Explorer", ":material/table_view:", page_dataset),
               ("eda", "Exploratory Data Analysis", ":material/monitoring:", page_eda),
               ("preprocessing", "Preprocessing & Features", ":material/tune:", page_preprocessing),
               ("performance", "Model Performance", ":material/leaderboard:", page_performance),
               ("diagnostics", "Prediction Diagnostics", ":material/troubleshoot:", page_diagnostics),
               ("methodology", "Methodology & Limitations", ":material/menu_book:", page_methodology)]
    PAGES.clear()
    for index, (path, title, icon, function) in enumerate(entries):
        page = bind(function)
        page.__name__ = f"page_{path}"
        PAGES[path] = st.Page(page, title=title, icon=icon, url_path=path, default=(index == 0))
    return st.navigation(list(PAGES.values()), position="sidebar")


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=":material/flight:", layout="wide", initial_sidebar_state="expanded")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    ctx = {"cfg": config.load_config()}
    navigation = build_navigation(ctx)  # first, so the menu is at the top of the sidebar and the controls sit below it
    ctx.update(global_controls(ctx["cfg"]))
    navigation.run()


if __name__ == "__main__":
    main()
