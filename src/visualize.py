"""Figures for the report and the demo, drawn with matplotlib and saved as PNG files in reports/figures.

Two kinds of figure, with different inputs:
  * EDA figures (engine lengths, the RUL cap, sensor correlation, sensor trends) use TRAINING data only.
  * Result figures (predicted vs true, residuals, error by RUL bin, trajectories, model comparison) are drawn from the
    prediction and metric files saved by train.py and evaluate.py. This module never trains or predicts, and it never
    reads the official test files: the test results arrive through evaluate.py's saved predictions.

Every title says which evaluation unit and protocol the numbers come from, because the units are never mixed:
    cv_oof_cut = out-of-fold simulated cut points; test = last window of each official test engine (Protocol A).
Missing inputs are skipped with a warning, so you can draw the figures that exist at any stage of the project.
Colours: one fixed colour per meaning (blue = main series), checked with the dataviz palette validator; numbers are
printed on the bars, so no meaning rests on colour alone.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files: works on a server or in a test with no screen
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, data_loader, error_analysis, evaluate, selection  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- look (one place to change it)
INK, MUTED, GRID, SURFACE = "#1f2328", "#59636e", "#e4e7ea", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # first three slots of the validated categorical palette
STYLE = {"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
         "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.linewidth": 0.8,
         "lines.linewidth": 1.2, "legend.frameon": False}
DPI = 150

PANEL_SOURCES = ("cv_oof_cut", "test")  # result figures show these two sources side by side
PANEL_LABELS = {"cv_oof_cut": "Out-of-fold cut points (cross-validation)",
                "test": "Official test set, Protocol A (last window per engine)",
                "val_cut": "Validation cut points", "val_window": "Validation windows",
                "cv_oof_window": "Out-of-fold windows"}
TRAJECTORY_SOURCES = ("cv_oof_window", "val_window")  # need a cycle column, so the test source is not used
EDA_ENGINES, EDA_SENSORS = 6, 4  # how many engines and sensors the trend figure shows


# ---------------------------------------------------------------- small helpers
def _use_style() -> None:
    plt.rcParams.update(STYLE)


def _clean(ax, grid_axis: str = "y") -> None:
    """Thin frame, light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> Path:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _load_panels(subset: str, model_name: str, sources: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """The saved prediction files that exist among `sources` (a missing one only drops its panel)."""
    frames = {}
    for source in sources:
        try:
            frames[source] = error_analysis.load_predictions(subset, model_name, source)
        except FileNotFoundError:
            logger.info("No %s predictions for %s on %s: that panel is left out.", source, model_name, subset)
    if not frames:
        raise FileNotFoundError(f"No saved predictions for {model_name} on {subset}. "
                                "Run `python -m src.train` (and `python -m src.evaluate` for the test panel).")
    return frames


def _panel_title(source: str, frame: pd.DataFrame) -> str:
    return f"{PANEL_LABELS[source]}\n{len(frame)} samples from {frame['unit_id'].nunique()} engines"


# ---------------------------------------------------------------- EDA figures (training data only)
def eda_frame(train: pd.DataFrame, cfg: dict, subset: str) -> pd.DataFrame:
    """Training rows with z-scored sensors, capped 'rul' and 'rul_uncapped' (for the EDA figures ONLY).

    The preprocessor is fitted on ALL training engines here. That is fine for looking at the data; it is not the
    model pipeline (train.py fits a fresh preprocessor on the right engines for every model).
    """
    pre = Preprocessor(cfg["condition_clusters"][subset], cfg["constant_std_threshold"], cfg["seed"]).fit(train)
    frame = pre.transform(data_loader.add_rul(train, cfg["rul_cap"]))
    frame["rul_uncapped"] = data_loader.add_uncapped_rul(train)["rul_uncapped"].to_numpy()
    return frame


def _sensor_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("sensor_")]


def _correlations(frame: pd.DataFrame) -> pd.Series:
    """|Pearson correlation| of each normalised sensor with capped RUL, largest first (NaN counts as 0)."""
    corr = frame[_sensor_columns(frame)].corrwith(frame["rul"]).abs().fillna(0.0)
    return corr.sort_values(ascending=False, kind="stable")


def plot_engine_lengths(frame: pd.DataFrame, subset: str) -> Path:
    """Histogram of engine lifetimes (cycles until failure) in the training set."""
    _use_style()
    lengths = frame.groupby("unit_id")["cycle"].max()
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    ax.hist(lengths, bins=20, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(lengths.median(), color=INK, linewidth=1, linestyle="--")
    ax.text(lengths.median(), ax.get_ylim()[1], f" median {lengths.median():.0f}", va="top", ha="left", color=INK)
    ax.set_xlabel("engine life (cycles until failure)")
    ax.set_ylabel("number of training engines")
    ax.set_title(f"{subset} training data: {len(lengths)} engines, life {lengths.min():.0f} to {lengths.max():.0f} cycles")
    _clean(ax)
    return _save(fig, f"engine_lengths_{subset}.png")


def plot_rul_cap_example(frame: pd.DataFrame, cap: float, subset: str) -> Path:
    """One engine (the median-length one): true RUL and the capped RUL the models are trained on."""
    _use_style()
    lengths = frame.groupby("unit_id")["cycle"].max().sort_values(kind="stable")
    unit = int(lengths.index[len(lengths) // 2])
    engine = frame[frame["unit_id"] == unit]
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    ax.plot(engine["cycle"], engine["rul_uncapped"], color=MUTED, linewidth=3.0, alpha=0.45, label="true RUL (uncapped)")
    ax.plot(engine["cycle"], engine["rul"], color=BLUE, linewidth=1.3, label=f"training label: RUL capped at {cap:g}")
    ax.set_xlabel("cycle")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_title(f"{subset} engine {unit}: why the label is capped")
    ax.legend(loc="upper right")
    _clean(ax)
    return _save(fig, f"rul_cap_example_{subset}.png")


def plot_sensor_rul_correlation(frame: pd.DataFrame, subset: str) -> Path:
    """Bar chart: which normalised sensors move with RUL. For inspection only: features are NOT chosen this way."""
    _use_style()
    corr = _correlations(frame)
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(corr) + 1.4), constrained_layout=True)
    positions = np.arange(len(corr))[::-1]  # strongest at the top
    ax.barh(positions, corr.to_numpy(), color=BLUE, height=0.7)
    for y, (name, value) in zip(positions, corr.items()):
        ax.text(value, y, f" {value:.2f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(positions, corr.index)
    ax.set_xlim(0, max(1.0, corr.max() * 1.15))
    ax.set_xlabel("|correlation| with capped RUL (training data)")
    ax.set_title(f"{subset}: sensors kept by the preprocessor, for inspection only")
    _clean(ax, "x")
    return _save(fig, f"sensor_rul_correlation_{subset}.png")


def plot_sensor_trends(frame: pd.DataFrame, subset: str, n_sensors: int = EDA_SENSORS, n_engines: int = EDA_ENGINES) -> Path:
    """Small multiples: the most RUL-correlated sensors against cycles before failure, for a few engines."""
    _use_style()
    sensors = list(_correlations(frame).index[:n_sensors])
    ids = np.sort(frame["unit_id"].unique())
    chosen = ids[np.unique(np.linspace(0, len(ids) - 1, min(n_engines, len(ids))).astype(int))]  # evenly spread ids
    columns = min(2, len(sensors))
    rows = int(np.ceil(len(sensors) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 2.8 * rows), squeeze=False,
                             sharex=True, constrained_layout=True)
    for ax, sensor in zip(axes.ravel(), sensors):
        for unit in chosen:
            engine = frame[frame["unit_id"] == unit]
            ax.plot(engine["rul_uncapped"], engine[sensor], color=BLUE, linewidth=0.8, alpha=0.6)
        ax.set_title(sensor)
        ax.set_ylabel("z-score")
        _clean(ax)
    axes[0][0].invert_xaxis()  # the x axis is shared, so ONE call flips all panels: failure is at the right edge
    for ax in axes.ravel()[len(sensors):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("cycles before failure")
    fig.suptitle(f"{subset}: normalised sensors of {len(chosen)} training engines (one line per engine)")
    return _save(fig, f"sensor_trends_{subset}.png")


# ---------------------------------------------------------------- result figures (saved prediction files)
def plot_pred_vs_true(subset: str, model_name: str, cfg: dict) -> Path:
    """Predicted against true RUL. Points on the dashed diagonal are perfect predictions."""
    _use_style()
    cap = cfg["rul_cap"]
    frames = _load_panels(subset, model_name, PANEL_SOURCES)
    fig, axes = plt.subplots(1, len(frames), figsize=(4.8 * len(frames), 4.9), squeeze=False, constrained_layout=True)
    for ax, (source, frame) in zip(axes[0], frames.items()):
        ax.scatter(frame["y_true"], frame["y_pred"], s=8, color=BLUE, alpha=0.6 if len(frame) <= 500 else 0.25, linewidths=0)
        ax.plot([0, cap], [0, cap], color=MUTED, linewidth=1, linestyle="--")
        ax.text(cap * 0.97, cap * 0.9, "perfect", color=MUTED, ha="right", rotation=45, rotation_mode="anchor")
        ax.set_xlim(-3, cap + 3)
        ax.set_ylim(-3, cap + 3)
        ax.set_aspect("equal")
        ax.set_xlabel("true RUL (cycles, capped)")
        ax.set_ylabel("predicted RUL (cycles)")
        ax.set_title(_panel_title(source, frame))
        _clean(ax, "both")
    fig.suptitle(f"{model_name} on {subset}: predicted vs true RUL")
    return _save(fig, f"pred_vs_true_{subset}_{model_name}.png")


def plot_residuals(subset: str, model_name: str, cfg: dict) -> Path:
    """Histogram of error = predicted - true. Left of 0 = predicted early (safe), right of 0 = predicted late (risky)."""
    _use_style()
    frames = _load_panels(subset, model_name, PANEL_SOURCES)
    errors = {source: (frame["y_pred"] - frame["y_true"]).to_numpy(dtype=float) for source, frame in frames.items()}
    limit = max(5.0, float(np.ceil(max(np.abs(e).max() for e in errors.values()) / 5.0) * 5.0))
    bins = np.arange(-limit, limit + 5.0, 5.0)
    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 3.9), squeeze=False,
                             sharex=True, constrained_layout=True)
    for ax, (source, frame) in zip(axes[0], frames.items()):
        e = errors[source]
        ax.hist(e, bins=bins, weights=np.full(len(e), 1.0 / len(e)), color=BLUE, edgecolor=SURFACE, linewidth=0.5)
        ax.axvline(0, color=INK, linewidth=1)
        ax.axvline(e.mean(), color=ORANGE, linewidth=1.4, linestyle="--")
        ax.set_xlabel("error = predicted - true RUL (cycles)\nnegative: predicted early, positive: predicted late")
        ax.set_ylabel("share of samples")
        ax.set_title(f"{_panel_title(source, frame)}\nmean error {e.mean():+.1f} cycles (orange dashed line)")
        _clean(ax)
    fig.suptitle(f"{model_name} on {subset}: error distribution")
    return _save(fig, f"residuals_{subset}_{model_name}.png")


def plot_error_by_rul_bin(subset: str, model_name: str, cfg: dict) -> Path:
    """Mean absolute error for each true-RUL bin (the near-failure bins matter most)."""
    _use_style()
    frames = _load_panels(subset, model_name, PANEL_SOURCES)
    bins = error_analysis.default_bins(cfg["rul_cap"])
    tables = {source: error_analysis.bin_errors(frame, bins) for source, frame in frames.items()}
    top = max(float(np.nanmax(t["mae"])) if t["mae"].notna().any() else 1.0 for t in tables.values())
    fig, axes = plt.subplots(1, len(frames), figsize=(5.2 * len(frames), 3.9), squeeze=False,
                             constrained_layout=True)
    for ax, (source, frame) in zip(axes[0], frames.items()):
        table = tables[source]
        positions = np.arange(len(table))
        ax.bar(positions, table["mae"].fillna(0.0), color=BLUE, width=0.7)  # an empty bin has no bar
        for x, (mae, n) in enumerate(zip(table["mae"], table["n_samples"])):
            ax.text(x, 0 if n == 0 else mae, "n=0" if n == 0 else f"{mae:.1f}\nn={n}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(positions, table["bin"])
        ax.set_ylim(0, top * 1.3)
        ax.set_xlabel("true RUL bin (cycles, capped)")
        ax.set_ylabel("mean absolute error (cycles)")
        ax.set_title(_panel_title(source, frame))
        _clean(ax)
    fig.suptitle(f"{model_name} on {subset}: error by true RUL")
    return _save(fig, f"error_by_rul_bin_{subset}_{model_name}.png")


def plot_trajectories(subset: str, model_name: str, cfg: dict) -> Path:
    """True and predicted RUL over time for the best, a typical and the worst engine (by mean absolute error)."""
    _use_style()
    source, frame = next(iter(_load_panels(subset, model_name, TRAJECTORY_SOURCES).items()))  # first source that exists
    ranked = error_analysis.worst_engines(frame, frame["unit_id"].nunique())  # largest MAE first
    wanted = [(ranked.loc[len(ranked) - 1, "unit_id"], "best"), (ranked.loc[len(ranked) // 2, "unit_id"], "typical"),
              (ranked.loc[0, "unit_id"], "worst")]
    seen, unique = set(), []
    for unit, label in wanted:  # with fewer than 3 engines, never draw the same engine twice
        if int(unit) not in seen:
            seen.add(int(unit))
            unique.append((int(unit), label))
    fig, axes = plt.subplots(1, len(unique), figsize=(4.6 * len(unique), 3.8), squeeze=False,
                             sharey=True, constrained_layout=True)
    for ax, (unit, label) in zip(axes[0], unique):
        engine = frame[frame["unit_id"] == unit].sort_values("cycle")
        mae = float(ranked.loc[ranked["unit_id"] == unit, "mae"].iloc[0])
        ax.plot(engine["cycle"], engine["y_true"], color=INK, linewidth=1.2, label="true RUL (capped)")
        ax.plot(engine["cycle"], engine["y_pred"], color=BLUE, linewidth=1.2, label="predicted RUL")
        ax.set_xlabel("cycle")
        ax.set_title(f"engine {unit}: {label} (MAE {mae:.1f})")
        _clean(ax)
    axes[0][0].set_ylabel("RUL (cycles)")
    axes[0][0].legend(loc="upper right")
    fig.suptitle(f"{model_name} on {subset}: {PANEL_LABELS[source].lower()}, every window of three engines")
    return _save(fig, f"trajectories_{subset}_{model_name}.png")


# ---------------------------------------------------------------- the model comparison
COMPARISON_SERIES = (("val_cut", None, "Validation cuts (optimistic: also used for choosing)", BLUE),
                     ("cv_oof_cut", None, "Out-of-fold cuts (cross-validation)", ORANGE),
                     ("test_last_window", "A", "Official test, Protocol A", AQUA))
COMPARISON_METRICS = (("rmse", "RMSE (cycles, lower is better)"),
                      ("nasa_score_mean", "NASA score per sample (lower is better)"))


def _table_value(table: pd.DataFrame, model: str, unit: str, protocol: str | None, column: str) -> float:
    rows = table[(table["model"] == model) & (table["eval_unit"] == unit)]
    if protocol is not None:
        rows = rows[rows["protocol"] == protocol]
    return float(rows[column].iloc[0]) if len(rows) else float("nan")


def plot_model_comparison(subset: str, cfg: dict) -> Path:
    """Grouped bars per model for three evaluation units. It shows numbers and ranks nothing.

    A * marks the default model chosen by src/selection.py (validation data only). Test bars are reported, never used.
    """
    _use_style()
    table = evaluate.read_comparison_table(subset)
    if table.empty:
        raise FileNotFoundError(f"model_comparison_{subset}.csv has no rows. Run `python -m src.evaluate` first.")
    try:
        default = selection.default_model_name(subset, cfg)
    except ValueError as error:
        logger.warning("Could not determine the default model for the figure: %s", error)
        default = None
    models = list(dict.fromkeys(table["model"]))
    labels = [("*" if m == default else "") + m + ("\n(reference)" if m in cfg["reference_models"] else "") for m in models]
    width = 0.26
    fig, axes = plt.subplots(1, len(COMPARISON_METRICS), figsize=(6.2 * len(COMPARISON_METRICS), 4.4),
                             squeeze=False, constrained_layout=True)
    for ax, (column, title) in zip(axes[0], COMPARISON_METRICS):
        highest = 0.0
        for j, (unit, protocol, _, color) in enumerate(COMPARISON_SERIES):
            values = np.array([_table_value(table, m, unit, protocol, column) for m in models])
            positions = np.arange(len(models)) + (j - 1) * width
            ax.bar(positions, np.nan_to_num(values, nan=0.0), width=width, color=color)
            for x, value in zip(positions, values):
                if np.isfinite(value):
                    ax.text(x, value, f"{value:.3g}", ha="center", va="bottom", fontsize=7)
            highest = max(highest, float(np.nanmax(values)) if np.isfinite(values).any() else 0.0)
        ax.set_ylim(0, highest * 1.15 if highest > 0 else 1.0)
        ax.set_xticks(np.arange(len(models)), labels)
        ax.set_title(f"{subset}: {title}")
        _clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for *_, color in COMPARISON_SERIES]
    fig.legend(handles, [label for _, _, label, _ in COMPARISON_SERIES], loc="outside upper center", ncol=3)
    note = ("* = default model chosen by src/selection.py from validation data. The units differ (sample counts and cut points), "
            "and the test set has one sample per engine, so small differences are noise.")
    fig.text(0.5, -0.03, note, ha="center", va="top", fontsize=8, color=MUTED, wrap=True)
    return _save(fig, f"model_comparison_{subset}.png")


# ---------------------------------------------------------------- everything at once
def make_all_figures(subset: str, cfg: dict) -> list[Path]:
    """Draw every figure whose inputs exist and return the saved paths. A missing input only logs a warning."""
    paths: list[Path] = []

    def attempt(function, *args) -> None:
        try:
            paths.append(function(*args))
        except FileNotFoundError as error:
            logger.warning("Skipped %s: %s", function.__name__, error)

    try:
        train = data_loader.load_train(subset)
    except FileNotFoundError as error:
        logger.warning("Training data not found, so the EDA figures are skipped: %s", error)
    else:
        frame = eda_frame(train, cfg, subset)
        attempt(plot_engine_lengths, frame, subset)
        attempt(plot_rul_cap_example, frame, cfg["rul_cap"], subset)
        attempt(plot_sensor_rul_correlation, frame, subset)
        attempt(plot_sensor_trends, frame, subset)

    enabled = config.enabled_models(cfg)
    for model_name in enabled + [m for m in cfg["reference_models"] if m not in enabled]:
        for function in (plot_pred_vs_true, plot_residuals, plot_error_by_rul_bin, plot_trajectories):
            attempt(function, subset, model_name, cfg)
    attempt(plot_model_comparison, subset, cfg)
    return paths


def main() -> None:
    """Draw all figures for the configured subset."""
    cfg = config.load_config()
    try:
        paths = make_all_figures(cfg["subset"], cfg)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not paths:
        raise SystemExit(f"No figures could be drawn for {cfg['subset']}: no training data and no saved results. "
                         "Place the data files (python scripts/check_data.py) and run `python -m src.train`.")
    logger.info("Wrote %d figures to %s", len(paths), config.FIG_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
