"""Analyze prediction error as a function of observed history length.

Protocol:
For each test engine in a given subset (e.g. FD001):
The engine was observed up to length L, with true remaining life R_true at L.
For each history step h (e.g. from 30 up to L in increments of 10):
- Slice the engine's sensor trajectory strictly up to cycle h: engine[engine["cycle"] <= h].
- Pass this causal history to src.predict.predict_latest (never exposing cycles > h).
- Ground truth at cycle h:
    rul_uncapped = R_true + (L - h)
    rul_capped = min(rul_uncapped, rul_cap)
- Record predicted RUL, true capped RUL, true uncapped RUL, and error (pred - true).

Aggregates across engines at each history length h:
- n_engines
- RMSE
- MAE
- Mean Error (bias: positive = late prediction / overestimate, negative = early prediction)
- Late-prediction percentage (percentage of engines where pred > true)

Saves:
- reports/metrics/history_length_error_<subset>.csv
- reports/figures/history_length_error_<subset>.png
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, evaluate, metrics, predict  # noqa: E402

logger = logging.getLogger(__name__)


def compute_history_length_curve(
    subset: str,
    model_name: str,
    cfg: dict,
    min_history: int = 30,
    step_size: int = 10,
) -> pd.DataFrame:
    """Compute prediction errors at varying observed history lengths across all test engines."""
    artifact = predict.load_artifact(subset, model_name)
    test_df, truth_df = evaluate.get_evaluation_set(subset)
    rul_cap = float(cfg["rul_cap"])

    # Map unit_id to truth
    end_rul_map = dict(zip(truth_df["unit_id"], truth_df["rul_true_uncapped"]))

    records = []

    # Group test engines
    for unit_id, engine in test_df.groupby("unit_id"):
        uid = int(unit_id)
        l_max = int(engine["cycle"].max())
        r_end = float(end_rul_map[uid])

        # Evaluate at history lengths h <= l_max
        max_eval_h = l_max
        h_values = list(range(min_history, max_eval_h + 1, step_size))
        if max_eval_h not in h_values:
            h_values.append(max_eval_h)

        for h in sorted(h_values):
            sub_engine = engine[engine["cycle"] <= h].copy()
            pred_info = predict.predict_latest(artifact, sub_engine, cfg["health_thresholds"])
            pred_rul = float(pred_info["rul_pred"])

            true_uncapped = r_end + (l_max - h)
            true_capped = min(true_uncapped, rul_cap)
            err = pred_rul - true_capped

            records.append({
                "unit_id": uid,
                "history_length": h,
                "true_capped": true_capped,
                "true_uncapped": true_uncapped,
                "pred_rul": pred_rul,
                "error": err,
                "is_late": err > 0.0,
            })

    df = pd.DataFrame(records)

    # Aggregate by history length
    curve_rows = []
    for h, group in df.groupby("history_length"):
        y_true = group["true_capped"].to_numpy()
        y_pred = group["pred_rul"].to_numpy()
        errs = group["error"].to_numpy()

        curve_rows.append({
            "subset": subset,
            "model": model_name,
            "history_length": int(h),
            "n_engines": len(group),
            "rmse": float(metrics.rmse(y_true, y_pred)),
            "mae": float(metrics.mae(y_true, y_pred)),
            "mean_error": float(np.mean(errs)),
            "median_error": float(np.median(errs)),
            "late_pred_pct": float(np.mean(group["is_late"]) * 100.0),
        })

    curve_df = pd.DataFrame(curve_rows).sort_values("history_length").reset_index(drop=True)
    return curve_df


def plot_history_length_curve(curve_df: pd.DataFrame, out_path: Path) -> Path:
    """Generate professional 2-panel plot of error metrics and bias vs history length."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, dpi=300)
    fig.patch.set_facecolor("white")

    h = curve_df["history_length"]
    model_name = curve_df["model"].iloc[0]
    subset = curve_df["subset"].iloc[0]

    # Panel 1: RMSE and MAE
    ax1.plot(h, curve_df["rmse"], marker="o", color="#1f77b4", linewidth=2, label="RMSE (cycles)")
    ax1.plot(h, curve_df["mae"], marker="s", color="#ff7f0e", linewidth=2, linestyle="--", label="MAE (cycles)")
    ax1.set_ylabel("Error (cycles)", fontsize=11, fontweight="bold")
    ax1.set_title(f"Prediction Error vs. Observed History Length ({subset} - {model_name})", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True)

    # Panel 2: Mean Error (Bias) and Engine Count
    ax2.plot(h, curve_df["mean_error"], marker="^", color="#2ca02c", linewidth=2, label="Mean Error (Bias: Pred - True)")
    ax2.axhline(0, color="black", linestyle="--", alpha=0.7, linewidth=1)
    ax2.set_xlabel("Observed History Length (cycles)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean Bias (cycles)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", frameon=True)

    # Secondary y-axis for number of contributing engines
    ax2_twin = ax2.twinx()
    ax2_twin.bar(h, curve_df["n_engines"], alpha=0.2, color="gray", width=4, label="Active Engines")
    ax2_twin.set_ylabel("Contributing Engines", fontsize=10, color="gray")
    ax2_twin.tick_params(axis="y", labelcolor="gray")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze prediction error vs observed history length.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS))
    parser.add_argument("--model", default=None, help="Model name (default: default model from selection)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = config.load_config()
    subset = args.subset

    from src import selection
    model_name = args.model or selection.default_model_name(subset, cfg)
    logger.info("Computing history length error curve for subset %s with model %s...", subset, model_name)

    curve_df = compute_history_length_curve(subset, model_name, cfg)
    out_csv = config.METRICS_DIR / f"history_length_error_{subset}.csv"
    curve_df.to_csv(out_csv, index=False)
    logger.info("Saved history length metrics to %s", out_csv)

    out_fig = config.FIG_DIR / f"history_length_error_{subset}.png"
    plot_history_length_curve(curve_df, out_fig)
    logger.info("Saved figure to %s", out_fig)

    print("\n=== History Length Error Summary ===")
    print(curve_df[["history_length", "n_engines", "rmse", "mae", "mean_error", "late_pred_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
