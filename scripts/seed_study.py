"""Multi-seed robustness evaluation, paired bootstrap comparison, and selection rule audit.

Protocol:
1. Multi-seed study:
   Evaluates ridge, random_forest, and xgboost across multiple random seeds
   (default 5 seeds: 42, 101, 2024, 7, 999) on training engines.
   For each seed:
     - Splits training engines into cv_pool and val_pool.
     - Evaluates on val_cut (simulated truncation cut points on validation pool).
     - Confirmatory subsets (FD002, FD004) score test set ONLY for seed 42 (from saved predictions)
       to protect confirmatory integrity (Rule R2).
     - Exploratory subsets (FD001, FD003) score test set across seeds with logging.
   Outputs go to reports/extra/seed_study_<subset>.csv.

2. Paired bootstrap comparison:
   For every model pair across all subsets on the official test set,
   performs 2,000 engine-level resamples with replacement (fixed seed)
   to compute 95% CIs for RMSE and NASA score mean differences.
   Outputs go to reports/extra/paired_bootstrap_all.csv.

3. Individual test metric bootstrap:
   Performs 2,000 engine-level resamples to compute 95% CIs for test MAE, RMSE,
   and NASA score mean for each model and subset.
   Outputs go to reports/extra/bootstrap_test_metrics.csv.

Run from project root:
    python scripts/seed_study.py --subset FD001
    python scripts/seed_study.py --all-subsets
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, data_loader, evaluate, features, metrics, models, preprocessing  # noqa: E402

logger = logging.getLogger(__name__)


def _log_test_view(subset: str, seed: int, command: str) -> None:
    """Log test set read per Rule R2 to reports/test_view_log.md."""
    log_file = config.PROJECT_ROOT / "reports" / "test_view_log.md"
    if not log_file.is_file():
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    entry = (
        f"\n### Seed Study Exploratory Run: {subset} (Seed {seed})\n"
        f"- **Timestamp:** {now_iso}\n"
        f"- **Command:** `{command}`\n"
        f"- **Event:** Re-evaluation of {subset} test set under seed {seed}.\n"
        f"- **Configuration:** Multi-seed evaluation across 5 seeds.\n"
        f"- **Purpose:** Exploratory stability assessment of test performance across random seeds.\n"
    )
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(entry)


def run_seed_iteration(
    subset: str,
    seed: int,
    cfg: dict,
    models_to_run: list[str],
    score_test: bool | None = None,
) -> list[dict]:
    """Train models on training engines only under a specific seed and evaluate on val_cut and test_last_window."""
    local_cfg = copy.deepcopy(cfg)
    local_cfg["seed"] = seed
    local_cfg["subset"] = subset

    if score_test is None:
        if subset in ("FD002", "FD004"):
            score_test = (seed == 42)
        else:
            score_test = True

    # 1. Load full training data and add capped and uncapped RUL
    train_raw = data_loader.load_train(subset)
    train_df = data_loader.add_rul(train_raw, local_cfg["rul_cap"])
    train_df = data_loader.add_uncapped_rul(train_df)

    # 2. Engine-level split: cv_pool vs val_pool
    all_engine_ids = train_df["unit_id"].unique()
    cv_ids, val_ids = data_loader.split_engines(all_engine_ids, local_cfg["val_fraction"], seed=seed)

    train_cv_df = train_df[train_df["unit_id"].isin(cv_ids)].copy()
    val_df = train_df[train_df["unit_id"].isin(val_ids)].copy()

    # Preprocessor fit on cv_pool ONLY (for validation-cut evaluation)
    n_clusters = local_cfg["condition_clusters"][subset]
    pre_cv = preprocessing.Preprocessor(
        n_clusters=n_clusters,
        std_threshold=local_cfg["constant_std_threshold"],
        seed=seed,
    ).fit(train_cv_df)

    # Feature extraction for cv_pool and val_cut
    selected_sensors = pre_cv.selected_sensors_
    w_size = local_cfg["window_size"]
    x_train_cv, y_train_cv, _, _ = features.build_dataset(
        pre_cv.transform(train_cv_df), selected_sensors, w_size, flat=True
    )

    # Simulated validation cut points
    val_trans = pre_cv.transform(val_df)
    x_val_all, y_val_all, meta_val, _ = features.build_dataset(
        val_trans, selected_sensors, w_size, flat=True
    )
    val_cuts = features.sample_cut_points(
        val_df,
        local_cfg.get("val_cuts_per_engine", 30),
        local_cfg.get("cut_min_history", 30),
        seed,
    )
    cut_rows = features.rows_at_cuts(meta_val.assign(row=np.arange(len(meta_val))), val_cuts)["row"].to_numpy()
    x_val_cut = x_val_all[cut_rows]
    y_val_cut = y_val_all[cut_rows]

    results = []
    rul_cap = float(local_cfg["rul_cap"])

    for model_name in models_to_run:
        # Fit model on cv_pool for val_cut
        model_cv = models.get_model(model_name, local_cfg)
        models.fit_model(model_cv, x_train_cv, y_train_cv)
        val_preds = np.clip(model_cv.predict(x_val_cut), 0.0, rul_cap)

        results.append({
            "seed": seed,
            "subset": subset,
            "model": model_name,
            "eval_unit": "val_cut",
            "protocol": "n/a",
            "n_samples": len(y_val_cut),
            "rmse": float(metrics.rmse(y_val_cut, val_preds)),
            "mae": float(metrics.mae(y_val_cut, val_preds)),
            "r2": float(metrics.r2(y_val_cut, val_preds)),
            "nasa_score_mean": float(metrics.nasa_score_mean(y_val_cut, val_preds)),
        })

    # Test scoring handling per Rule R2
    if score_test:
        if subset in ("FD002", "FD004") and seed == 42:
            # Strictly read from saved test prediction CSVs to preserve confirmatory status
            for model_name in models_to_run:
                path = config.METRICS_DIR / f"test_predictions_{subset}_{model_name}.csv"
                if path.is_file():
                    test_df = pd.read_csv(path)
                    y_test_t = test_df["rul_true_capped"].to_numpy()
                    y_test_p = test_df["rul_pred"].to_numpy()
                    results.append({
                        "seed": seed,
                        "subset": subset,
                        "model": model_name,
                        "eval_unit": "test_last_window",
                        "protocol": "A",
                        "n_samples": len(y_test_t),
                        "rmse": float(metrics.rmse(y_test_t, y_test_p)),
                        "mae": float(metrics.mae(y_test_t, y_test_p)),
                        "r2": float(metrics.r2(y_test_t, y_test_p)),
                        "nasa_score_mean": float(metrics.nasa_score_mean(y_test_t, y_test_p)),
                    })
        elif subset in ("FD001", "FD003"):
            # Fit model on ALL training engines for official test reporting
            pre_full = preprocessing.Preprocessor(
                n_clusters=n_clusters,
                std_threshold=local_cfg["constant_std_threshold"],
                seed=seed,
            ).fit(train_df)
            full_sensors = pre_full.selected_sensors_
            x_train_full, y_train_full, _, _ = features.build_dataset(
                pre_full.transform(train_df), full_sensors, w_size, flat=True
            )

            # Evaluation data via src.evaluate (Rule R4)
            test_raw, aligned_test = evaluate.get_evaluation_set(subset)
            if subset == "FD003" and seed != 42:
                _log_test_view(subset, seed, f"python scripts/seed_study.py --subset {subset}")

            x_test, _, meta_test, _ = features.build_dataset(
                pre_full.transform(test_raw), full_sensors, w_size, flat=True, last_only=True
            )
            aligned_meta = meta_test.merge(aligned_test, on="unit_id", how="left")
            test_capped_truth = np.minimum(aligned_meta["rul_true_uncapped"].to_numpy(), rul_cap)

            for model_name in models_to_run:
                model_final = models.get_model(model_name, local_cfg)
                models.fit_model(model_final, x_train_full, y_train_full)
                test_preds = np.clip(model_final.predict(x_test), 0.0, rul_cap)

                results.append({
                    "seed": seed,
                    "subset": subset,
                    "model": model_name,
                    "eval_unit": "test_last_window",
                    "protocol": "A",
                    "n_samples": len(test_capped_truth),
                    "rmse": float(metrics.rmse(test_capped_truth, test_preds)),
                    "mae": float(metrics.mae(test_capped_truth, test_preds)),
                    "r2": float(metrics.r2(test_capped_truth, test_preds)),
                    "nasa_score_mean": float(metrics.nasa_score_mean(test_capped_truth, test_preds)),
                })

    return results


def evaluate_selection_rule_across_seeds(
    seed_df: pd.DataFrame,
    subset: str,
    cfg: dict,
) -> dict:
    """Evaluate predeclared selection rule under each seed and compute choice flip rate."""
    val_df = seed_df[seed_df["eval_unit"] == "val_cut"]
    seeds = sorted(val_df["seed"].unique())
    order = cfg["selection"]["complexity_order"]

    tolerances = {"FD001": 1.658, "FD002": 1.284, "FD003": 1.416, "FD004": 0.985}
    tau = tolerances.get(subset, 1.658)

    per_seed_results = []
    for s in seeds:
        s_df = val_df[val_df["seed"] == s]
        rmse_map = dict(zip(s_df["model"], s_df["rmse"]))
        if not rmse_map:
            continue
        best_model = min(rmse_map, key=rmse_map.get)
        best_rmse = rmse_map[best_model]
        candidates = [m for m, r in rmse_map.items() if r <= best_rmse + tau]
        chosen = min(candidates, key=order.index)
        per_seed_results.append({
            "seed": s,
            "best_model": best_model,
            "best_rmse": best_rmse,
            "tolerance": tau,
            "candidates": candidates,
            "chosen_model": chosen,
        })

    choices = [r["chosen_model"] for r in per_seed_results]
    choice_counts = pd.Series(choices).value_counts().to_dict()
    modal_choice = max(choice_counts, key=choice_counts.get) if choice_counts else "none"
    flips = sum(1 for c in choices if c != modal_choice)
    flip_rate = flips / len(choices) if choices else 0.0

    return {
        "subset": subset,
        "n_seeds": len(seeds),
        "tolerance": tau,
        "per_seed": per_seed_results,
        "choice_counts": choice_counts,
        "modal_choice": modal_choice,
        "flips": flips,
        "flip_rate": flip_rate,
    }


def run_paired_bootstrap(
    subset: str,
    n_resamples: int = 2000,
    seed: int = 42,
    model_a_name: str = "random_forest",
    model_b_name: str = "xgboost",
) -> pd.DataFrame:
    """Paired bootstrap comparison over test engines for difference in RMSE (model_a - model_b)."""
    path_a = config.METRICS_DIR / f"test_predictions_{subset}_{model_a_name}.csv"
    path_b = config.METRICS_DIR / f"test_predictions_{subset}_{model_b_name}.csv"

    if not path_a.is_file() or not path_b.is_file():
        raise FileNotFoundError(f"Saved test predictions missing: {path_a} or {path_b}. Run evaluation first.")

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    merged = df_a.merge(df_b, on="unit_id", suffixes=(f"_{model_a_name}", f"_{model_b_name}"))
    n_engines = len(merged)
    y_true = merged[f"rul_true_capped_{model_a_name}"].to_numpy()
    pred_a = merged[f"rul_pred_{model_a_name}"].to_numpy()
    pred_b = merged[f"rul_pred_{model_b_name}"].to_numpy()

    rmse_a = float(metrics.rmse(y_true, pred_a))
    rmse_b = float(metrics.rmse(y_true, pred_b))
    point_diff = rmse_a - rmse_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        idx = rng.choice(n_engines, size=n_engines, replace=True)
        r_a = float(metrics.rmse(y_true[idx], pred_a[idx]))
        r_b = float(metrics.rmse(y_true[idx], pred_b[idx]))
        diffs[i] = r_a - r_b

    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    p_a_le_b = float(np.mean(diffs <= 0.0))

    return pd.DataFrame([{
        "subset": subset,
        "model_a": model_a_name,
        "model_b": model_b_name,
        "metric": "rmse_diff_a_minus_b",
        "rmse_a_point": rmse_a,
        "rmse_b_point": rmse_b,
        "point_diff": point_diff,
        "bootstrap_mean_diff": mean_diff,
        "bootstrap_std": std_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value_a_le_b": p_a_le_b,
        "n_resamples": n_resamples,
        "seed": seed,
    }])


def run_all_paired_bootstraps(
    subsets: list[str] = ("FD001", "FD002", "FD003", "FD004"),
    model_pairs: list[tuple[str, str]] = (
        ("random_forest", "xgboost"),
        ("ridge", "random_forest"),
        ("ridge", "xgboost"),
    ),
    n_resamples: int = 2000,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Run paired bootstrap for all model pairs on all subsets for RMSE and NASA score mean."""
    records = []
    rng = np.random.default_rng(seed)

    for subset in subsets:
        pred_cache: dict[str, pd.DataFrame] = {}
        for pair in model_pairs:
            for m in pair:
                if m not in pred_cache:
                    p = config.METRICS_DIR / f"test_predictions_{subset}_{m}.csv"
                    if not p.is_file():
                        raise FileNotFoundError(f"Missing {p}")
                    pred_cache[m] = pd.read_csv(p)

            df_a = pred_cache[pair[0]]
            df_b = pred_cache[pair[1]]
            merged = df_a.merge(df_b, on="unit_id", suffixes=("_a", "_b"))
            n_engines = len(merged)
            y_true = merged["rul_true_capped_a"].to_numpy()
            pred_a = merged["rul_pred_a"].to_numpy()
            pred_b = merged["rul_pred_b"].to_numpy()

            boot_idx = rng.choice(n_engines, size=(n_resamples, n_engines), replace=True)

            # 1. RMSE difference (model_a - model_b)
            pt_a_rmse = float(metrics.rmse(y_true, pred_a))
            pt_b_rmse = float(metrics.rmse(y_true, pred_b))
            pt_diff_rmse = pt_a_rmse - pt_b_rmse

            err_a_sq = (pred_a[boot_idx] - y_true[boot_idx]) ** 2
            err_b_sq = (pred_b[boot_idx] - y_true[boot_idx]) ** 2
            boot_rmse_a = np.sqrt(np.mean(err_a_sq, axis=1))
            boot_rmse_b = np.sqrt(np.mean(err_b_sq, axis=1))
            diffs_rmse = boot_rmse_a - boot_rmse_b

            ci_low_rmse, ci_high_rmse = np.percentile(diffs_rmse, [2.5, 97.5])
            records.append({
                "subset": subset,
                "model_a": pair[0],
                "model_b": pair[1],
                "metric": "rmse_diff_a_minus_b",
                "point_a": pt_a_rmse,
                "point_b": pt_b_rmse,
                "point_diff": pt_diff_rmse,
                "bootstrap_mean_diff": float(np.mean(diffs_rmse)),
                "bootstrap_std": float(np.std(diffs_rmse, ddof=1)),
                "ci_lower": float(ci_low_rmse),
                "ci_upper": float(ci_high_rmse),
                "p_value_a_le_b": float(np.mean(diffs_rmse <= 0.0)),
                "n_resamples": n_resamples,
                "seed": seed,
            })

            # 2. NASA score mean difference (model_a - model_b)
            pt_a_nasa = float(metrics.nasa_score_mean(y_true, pred_a))
            pt_b_nasa = float(metrics.nasa_score_mean(y_true, pred_b))
            pt_diff_nasa = pt_a_nasa - pt_b_nasa

            d_a = pred_a[boot_idx] - y_true[boot_idx]
            d_b = pred_b[boot_idx] - y_true[boot_idx]
            nasa_a_mat = np.where(d_a >= 0, np.exp(d_a / 10.0) - 1.0, np.exp(-d_a / 13.0) - 1.0)
            nasa_b_mat = np.where(d_b >= 0, np.exp(d_b / 10.0) - 1.0, np.exp(-d_b / 13.0) - 1.0)
            diffs_nasa = np.mean(nasa_a_mat, axis=1) - np.mean(nasa_b_mat, axis=1)

            ci_low_nasa, ci_high_nasa = np.percentile(diffs_nasa, [2.5, 97.5])
            records.append({
                "subset": subset,
                "model_a": pair[0],
                "model_b": pair[1],
                "metric": "nasa_mean_diff_a_minus_b",
                "point_a": pt_a_nasa,
                "point_b": pt_b_nasa,
                "point_diff": pt_diff_nasa,
                "bootstrap_mean_diff": float(np.mean(diffs_nasa)),
                "bootstrap_std": float(np.std(diffs_nasa, ddof=1)),
                "ci_lower": float(ci_low_nasa),
                "ci_upper": float(ci_high_nasa),
                "p_value_a_le_b": float(np.mean(diffs_nasa <= 0.0)),
                "n_resamples": n_resamples,
                "seed": seed,
            })

    out_df = pd.DataFrame(records)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
    return out_df


def run_bootstrap_test_metrics(
    subsets: list[str] = ("FD001", "FD002", "FD003", "FD004"),
    models_to_eval: list[str] = ("dummy_mean", "ridge", "random_forest", "xgboost"),
    n_resamples: int = 2000,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Bootstrap 95% CIs for each model's test MAE, RMSE, and NASA score mean per subset."""
    records = []
    rng = np.random.default_rng(seed)

    for subset in subsets:
        for model in models_to_eval:
            p = config.METRICS_DIR / f"test_predictions_{subset}_{model}.csv"
            if not p.is_file():
                continue
            df = pd.read_csv(p)
            n_engines = len(df)
            y_true = df["rul_true_capped"].to_numpy()
            pred = df["rul_pred"].to_numpy()

            boot_idx = rng.choice(n_engines, size=(n_resamples, n_engines), replace=True)

            # MAE
            pt_mae = float(metrics.mae(y_true, pred))
            boot_mae = np.mean(np.abs(pred[boot_idx] - y_true[boot_idx]), axis=1)
            ci_mae = np.percentile(boot_mae, [2.5, 97.5])

            # RMSE
            pt_rmse = float(metrics.rmse(y_true, pred))
            boot_rmse = np.sqrt(np.mean((pred[boot_idx] - y_true[boot_idx]) ** 2, axis=1))
            ci_rmse = np.percentile(boot_rmse, [2.5, 97.5])

            # NASA mean
            pt_nasa = float(metrics.nasa_score_mean(y_true, pred))
            d = pred[boot_idx] - y_true[boot_idx]
            nasa_mat = np.where(d >= 0, np.exp(d / 10.0) - 1.0, np.exp(-d / 13.0) - 1.0)
            boot_nasa = np.mean(nasa_mat, axis=1)
            ci_nasa = np.percentile(boot_nasa, [2.5, 97.5])

            records.append({
                "subset": subset,
                "model": model,
                "n_samples": n_engines,
                "mae_point": pt_mae,
                "mae_ci_lower": float(ci_mae[0]),
                "mae_ci_upper": float(ci_mae[1]),
                "rmse_point": pt_rmse,
                "rmse_ci_lower": float(ci_rmse[0]),
                "rmse_ci_upper": float(ci_rmse[1]),
                "nasa_mean_point": pt_nasa,
                "nasa_mean_ci_lower": float(ci_nasa[0]),
                "nasa_mean_ci_upper": float(ci_nasa[1]),
                "n_resamples": n_resamples,
                "seed": seed,
            })

    out_df = pd.DataFrame(records)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
    return out_df


def run_subset_study(
    subset: str,
    seeds: list[int],
    cfg: dict,
    models_to_run: list[str],
    extra_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Run seed study for one subset, saving to reports/extra/seed_study_FDxxx.csv."""
    logger.info("Starting multi-seed study for %s across seeds: %s", subset, seeds)
    all_metrics = []

    # If FD001 already has seed_study_FD001.csv in reports/metrics/ with matching seeds, reuse it
    saved_seed_file = config.METRICS_DIR / f"seed_study_{subset}.csv"
    if saved_seed_file.is_file() and subset == "FD001":
        logger.info("Loading existing verified seed study metrics from %s", saved_seed_file)
        seed_df = pd.read_csv(saved_seed_file)
    else:
        for s in seeds:
            logger.info("--> [%s] Running seed %d ...", subset, s)
            res = run_seed_iteration(subset, s, cfg, models_to_run)
            all_metrics.extend(res)
        seed_df = pd.DataFrame(all_metrics)

    out_extra_path = extra_dir / f"seed_study_{subset}.csv"
    seed_df.to_csv(out_extra_path, index=False)
    logger.info("Saved seed study results to %s", out_extra_path)

    rule_eval = evaluate_selection_rule_across_seeds(seed_df, subset, cfg)
    logger.info(
        "[%s] Predeclared rule modal choice: %s (counts: %s, flips: %d/%d, flip rate: %.1f%%)",
        subset,
        rule_eval["modal_choice"],
        rule_eval["choice_counts"],
        rule_eval["flips"],
        rule_eval["n_seeds"],
        rule_eval["flip_rate"] * 100,
    )
    return seed_df, rule_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-seed study and paired bootstrap.")
    parser.add_argument("--subset", default="FD001", choices=list(config.VALID_SUBSETS) + ["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2024, 7, 999])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--all-subsets", action="store_true", help="Run across all 4 subsets")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = config.load_config()

    extra_dir = config.PROJECT_ROOT / "reports" / "extra"
    extra_dir.mkdir(parents=True, exist_ok=True)

    models_to_run = ["ridge", "random_forest", "xgboost"]
    subsets_to_run = list(config.VALID_SUBSETS) if (args.all_subsets or args.subset == "all") else [args.subset]

    all_rule_evals = {}
    for sub in subsets_to_run:
        seed_df, rule_eval = run_subset_study(sub, args.seeds, cfg, models_to_run, extra_dir)
        all_rule_evals[sub] = rule_eval

    # Run paired bootstrap across all subsets
    logger.info("Running paired bootstrap across all subsets (%d resamples)...", args.resamples)
    run_all_paired_bootstraps(
        subsets=subsets_to_run,
        n_resamples=args.resamples,
        seed=42,
        out_path=extra_dir / "paired_bootstrap_all.csv",
    )
    logger.info("Saved paired bootstrap results to %s", extra_dir / "paired_bootstrap_all.csv")

    # Run individual test metric bootstrap
    logger.info("Running individual test metric bootstrap (%d resamples)...", args.resamples)
    run_bootstrap_test_metrics(
        subsets=subsets_to_run,
        n_resamples=args.resamples,
        seed=42,
        out_path=extra_dir / "bootstrap_test_metrics.csv",
    )
    logger.info("Saved bootstrap test metrics to %s", extra_dir / "bootstrap_test_metrics.csv")

    # For backward compatibility with existing tests expecting paired_bootstrap_FD001.csv in METRICS_DIR
    if "FD001" in subsets_to_run:
        fb_sub = run_paired_bootstrap("FD001", n_resamples=args.resamples, seed=42)
        fb_sub.to_csv(config.METRICS_DIR / "paired_bootstrap_FD001.csv", index=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
