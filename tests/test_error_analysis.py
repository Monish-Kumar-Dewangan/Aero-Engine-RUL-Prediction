import logging, math
import numpy as np, pandas as pd, pytest
from src import config, error_analysis as ea, evaluate, train

def frame(y_true, y_pred, unit_id=None):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    n = len(y_true)
    return pd.DataFrame({"unit_id": unit_id if unit_id is not None else np.arange(1, n + 1), "cycle": np.arange(n),
                         "y_true": y_true, "y_true_uncapped": y_true, "y_pred_raw": y_pred, "y_pred": y_pred})

DF = frame([5, 10, 30, 80, 100, 125, 125], [10, 5, 30, 70, 110, 100, 125])   # errors 5,-5,0,-10,10,-25,0

def test_bins_hand_computed():
    t = ea.bin_errors(DF)
    assert list(t.columns) == ["bin"] + ea.STAT_COLUMNS
    assert t["bin"].tolist() == ["0-25", "25-50", "50-75", "75-100", "100-125"]
    assert t["n_samples"].tolist() == [2, 1, 0, 1, 3]
    r = t.set_index("bin")
    assert r.loc["0-25", "mae"] == 5 and r.loc["0-25", "rmse"] == 5 and r.loc["0-25", "mean_error"] == 0
    assert r.loc["0-25", "frac_early"] == 0.5 and r.loc["0-25", "frac_late"] == 0.5
    assert r.loc["25-50", ["mae", "frac_early", "frac_late"]].tolist() == [0, 0, 0]
    assert t.loc[2, ["mae", "rmse", "mean_error", "frac_early", "frac_late"]].isna().all()
    assert r.loc["75-100", "mean_error"] == -10 and r.loc["75-100", "frac_early"] == 1
    assert r.loc["100-125", "mae"] == pytest.approx(35 / 3) and r.loc["100-125", "rmse"] == pytest.approx(math.sqrt(725 / 3))
    assert r.loc["100-125", "frac_early"] == pytest.approx(1 / 3) and r.loc["100-125", "frac_late"] == pytest.approx(1 / 3)

def test_bin_boundaries_and_outside(caplog):
    d = frame([0, 25, 50, 125, 130, -1], [0, 0, 0, 0, 0, 0])
    t = ea.bin_errors(d, (0, 25, 50, 125))
    assert t["n_samples"].tolist() == [1, 1, 2]  # 0 -> first, 25 -> second, 50 and 125 -> last
    assert "2 of 6 samples" in caplog.text
    with pytest.raises(ValueError, match="strictly increasing"): ea.bin_errors(DF, (0, 25, 25))
    with pytest.raises(ValueError, match="at least two"): ea.bin_errors(DF, (5,))
    with pytest.raises(ValueError, match="y_pred"): ea.bin_errors(DF.drop(columns="y_pred"))
    with pytest.raises(ValueError, match="finite"): ea.bin_errors(frame([1], [np.nan]))

def test_default_bins():
    assert ea.default_bins(125) == (0, 25, 50, 75, 100, 125)
    assert ea.default_bins(30) == (0, 25, 30)
    assert ea.default_bins(100) == (0, 25, 50, 75, 100)
    assert ea.default_bins(10) == (0, 10)

def test_early_late_near_worst():
    s = ea.early_late_summary(DF)
    assert s["n_samples"] == 7 and s["frac_early"] == pytest.approx(3 / 7) and s["frac_late"] == pytest.approx(2 / 7)
    assert s["frac_exact"] == pytest.approx(2 / 7) and s["mean_error"] == pytest.approx(-25 / 7)
    n = ea.near_failure_metrics(DF, 30)  # true RUL 5,10,30 -> errors 5,-5,0
    assert n["threshold"] == 30 and n["n_samples"] == 3 and n["mae"] == pytest.approx(10 / 3) and n["mean_error"] == 0
    assert ea.near_failure_metrics(DF, 1)["n_samples"] == 0 and math.isnan(ea.near_failure_metrics(DF, 1)["mae"])
    assert ea.near_failure_metrics(DF)["threshold"] == 30
    # Near-failure selection uses uncapped truth, even when the reported label was capped.
    uncapped = frame([125, 125, 125], [120, 110, 100])
    uncapped["y_true_uncapped"] = [29, 30, 31]
    assert ea.near_failure_metrics(uncapped)["n_samples"] == 2
    d = frame([10, 10, 20, 20, 30], [20, 30, 20, 21, 30], unit_id=[1, 1, 2, 2, 3])
    w = ea.worst_engines(d, 2)
    assert w["unit_id"].tolist() == [1, 2] and w["n_samples"].tolist() == [2, 2]
    assert w.loc[0, "mae"] == 15 and w.loc[0, "max_abs_error"] == 20 and w.loc[0, "mean_error"] == 15
    assert w.loc[1, "mae"] == 0.5 and len(ea.worst_engines(d, 10)) == 3
    tie = frame([10, 10], [12, 12], unit_id=[7, 3])
    assert ea.worst_engines(tie)["unit_id"].tolist() == [3, 7]
    with pytest.raises(ValueError): ea.worst_engines(d, 0)
    with pytest.raises(ValueError, match="unit_id"): ea.worst_engines(d.drop(columns="unit_id"))

SUMMARY = dict(source="cv_oof_cut", n_samples=100, n_engines=20, mae=10.0, rmse=13.0, mean_error=-1.5, frac_early=0.5,
               frac_late=0.5, near_failure_threshold=30, near_failure_n=12, near_failure_mae=20.0, near_failure_bias=4.0,
               worst_bin="100-125", worst_bin_mae=22.5, worst_bin_n=40)

def test_interpret_statements_follow_the_numbers():
    t = ea.interpret(SUMMARY)
    assert "100 samples from 20 engines" in t and "10.0 cycles (RMSE 13.0)" in t and "-1.5" in t
    assert "not one-sided: 50% early and 50% late" in t
    assert "larger than the overall error" in t and "later than it happens (+4.0 cycles)" in t and "12 samples" in t
    assert "100-125 range (22.5 cycles, 40 samples)" in t
    assert "statistically stronger view" in t
    late = ea.interpret(dict(SUMMARY, frac_late=0.7, frac_early=0.3))
    assert "70% of the predictions are LATE" in late and "risky" in late
    early = ea.interpret(dict(SUMMARY, frac_late=0.3, frac_early=0.7))
    assert "70% of the predictions are EARLY" in early and "conservative" in early
    assert "smaller than" in ea.interpret(dict(SUMMARY, near_failure_mae=5.0))
    assert "similar to" in ea.interpret(dict(SUMMARY, near_failure_mae=10.5))
    assert "earlier than it happens (-3.0" in ea.interpret(dict(SUMMARY, near_failure_bias=-3.0))
    none = ea.interpret(dict(SUMMARY, near_failure_n=0, near_failure_mae=float("nan"), near_failure_bias=float("nan")))
    assert "No samples are within 30 cycles of failure" in none and "nan" not in none
    nobin = ea.interpret(dict(SUMMARY, worst_bin=None, worst_bin_mae=float("nan"), worst_bin_n=0))
    assert "largest typical error" not in nobin
    zero = ea.interpret(dict(SUMMARY, mae=0.0, near_failure_mae=0.0))
    assert "not comparable with" in zero
    # exactly at the 60% boundary is NOT one-sided
    edge = ea.interpret(dict(SUMMARY, frac_late=0.6, frac_early=0.4))
    assert "not one-sided" in edge
    test = ea.interpret(dict(SUMMARY, source="test", n_samples=100))
    assert "only 100 samples" in test and "noisy" in test
    assert "optimistic" in ea.interpret(dict(SUMMARY, source="val_cut")) and "optimistic" in ea.interpret(dict(SUMMARY, source="val_window"))
    assert "different distribution" in ea.interpret(dict(SUMMARY, source="cv_oof_window"))
    with pytest.raises(ValueError, match="missing key"): ea.interpret({"source": "test"})

@pytest.fixture()
def results(small_cfg, raw_files):
    train.train_model("FD001", "ridge", small_cfg)
    evaluate.evaluate_model("FD001", "ridge", small_cfg)
    return small_cfg

def test_load_predictions_both_schemas(results, raw_files):
    t = ea.load_predictions("FD001", "ridge", "test")
    assert list(t.columns) == ea.PREDICTION_COLUMNS and len(t) == 6 and t["cycle"].isna().all()
    raw = pd.read_csv(config.METRICS_DIR / "test_predictions_FD001_ridge.csv")
    np.testing.assert_array_equal(t["y_true"], raw["rul_true_capped"]); np.testing.assert_array_equal(t["y_pred"], raw["rul_pred"])
    np.testing.assert_array_equal(t["y_true_uncapped"], raw["rul_true_uncapped"]); np.testing.assert_array_equal(t["y_pred_raw"], raw["rul_pred_raw"])
    for src, prefix in (("val_cut", "val_cut"), ("val_window", "val_window"), ("cv_oof_cut", "oof_cut"), ("cv_oof_window", "oof_window")):
        f = ea.load_predictions("FD001", "ridge", src)
        pd.testing.assert_frame_equal(f, pd.read_csv(config.METRICS_DIR / f"{prefix}_FD001_ridge.csv")[ea.PREDICTION_COLUMNS])
        assert f["cycle"].notna().all()

def test_load_errors(results):
    with pytest.raises(ValueError, match="source must be"): ea.load_predictions("FD001", "ridge", "nope")
    with pytest.raises(FileNotFoundError, match=r"python -m src\.evaluate"): ea.load_predictions("FD001", "xgboost", "test")
    with pytest.raises(FileNotFoundError, match=r"python -m src\.train"): ea.load_predictions("FD001", "xgboost", "val_cut")
    p = config.METRICS_DIR / "val_cut_FD001_ridge.csv"
    good = pd.read_csv(p)
    good.drop(columns=["cycle"]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing column.*cycle"): ea.load_predictions("FD001", "ridge", "val_cut")
    good.iloc[:0].to_csv(p, index=False)
    with pytest.raises(ValueError, match="no rows"): ea.load_predictions("FD001", "ridge", "val_cut")
    g2 = good.copy(); g2.loc[0, "y_pred"] = np.nan; g2.to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing values"): ea.load_predictions("FD001", "ridge", "val_cut")
    t = config.METRICS_DIR / "test_predictions_FD001_ridge.csv"
    pd.read_csv(t).drop(columns=["rul_pred"]).to_csv(t, index=False)
    with pytest.raises(ValueError, match="missing column.*rul_pred"): ea.load_predictions("FD001", "ridge", "test")

def test_run_error_analysis_all_sources(results, caplog):
    cfg = results
    caplog.set_level(logging.INFO)
    for src in ea.SOURCES:
        out = ea.run_error_analysis("FD001", "ridge", cfg, src)
        assert set(out) == {"summary", "bins", "worst_engines", "near_failure", "early_late", "interpretation", "path"}
        assert out["path"] == config.METRICS_DIR / f"error_analysis_FD001_ridge_{src}.csv" and out["path"].exists()
        saved = pd.read_csv(out["path"])
        assert list(saved.columns) == ["section", "name"] + ea.STAT_COLUMNS
        assert saved["section"].tolist()[0] == "overall" and set(saved["section"]) == {"overall", "bin", "near_failure", "worst_engine"}
        assert saved[saved.section == "bin"]["name"].tolist() == ["0-25", "25-30"]  # cap 30 in the test config
        assert saved[saved.section == "near_failure"]["name"].iloc[0] == "true_rul<=30"
        assert (saved[saved.section == "worst_engine"]["name"].str.startswith("engine_")).all()
        assert len(saved[saved.section == "worst_engine"]) <= 10
        assert out["interpretation"] in caplog.text and f"[{src}]" in out["interpretation"]
        f = ea.load_predictions("FD001", "ridge", src)
        err = (f["y_pred"] - f["y_true"]).to_numpy()
        assert out["summary"]["mae"] == pytest.approx(np.abs(err).mean()) and out["summary"]["n_samples"] == len(f)
        assert out["summary"]["n_engines"] == f["unit_id"].nunique()
        assert saved[saved.section == "bin"]["n_samples"].sum() == len(f)   # every sample lands in a bin (cap 30)
        assert out["early_late"]["mean_error"] == pytest.approx(err.mean())
    t = ea.run_error_analysis("FD001", "ridge", cfg, "test")
    assert "only 6 samples" in t["interpretation"] and t["summary"]["n_engines"] == 6

def test_main(results, monkeypatch, caplog):
    monkeypatch.setattr(config, "load_config", lambda path=None: results)
    caplog.set_level(logging.INFO)
    ea.main()
    assert "Wrote 5 error-analysis files" in caplog.text   # ridge: 5 sources; the other models were never trained
    assert len(list(config.METRICS_DIR.glob("error_analysis_FD001_*.csv"))) == 5


def test_run_error_analysis_uses_fixed_30_cycle_threshold(results):
    cfg = dict(results, health_thresholds={"critical": 10, "warning": 20})
    out = ea.run_error_analysis("FD001", "ridge", cfg, "val_cut")
    assert out["summary"]["near_failure_threshold"] == 30

def test_main_nothing(small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda path=None: small_cfg)
    with pytest.raises(SystemExit, match="No saved prediction files"): ea.main()

def test_main_reports_a_broken_file(results, monkeypatch):
    p = config.METRICS_DIR / "val_cut_FD001_ridge.csv"; pd.read_csv(p).drop(columns=["cycle"]).to_csv(p, index=False)
    monkeypatch.setattr(config, "load_config", lambda path=None: results)
    with pytest.raises(SystemExit, match="missing column"): ea.main()


def test_worst_bin_and_summary_from_a_controlled_file():
    """Hand-made validation file: errors +1,+1,+3,-3,+20 in bins 0-25,0-25,50-75,50-75,100-125 (cap 125)."""
    cfg = config.load_config()  # the real config: cap 125, critical threshold 30
    f = frame([5, 10, 60, 60, 110], [6, 11, 63, 57, 130], unit_id=[1, 1, 2, 2, 3])
    f.to_csv(config.METRICS_DIR / "val_cut_FD001_ridge.csv", index=False)
    out = ea.run_error_analysis("FD001", "ridge", cfg, "val_cut")
    s = out["summary"]
    assert s["worst_bin"] == "100-125" and s["worst_bin_mae"] == 20 and s["worst_bin_n"] == 1
    assert s["n_samples"] == 5 and s["n_engines"] == 3 and s["mae"] == pytest.approx(28 / 5)
    assert s["near_failure_threshold"] == 30 and s["near_failure_n"] == 2 and s["near_failure_mae"] == 1
    assert out["bins"]["bin"].tolist() == ["0-25", "25-50", "50-75", "75-100", "100-125"]
    assert out["bins"]["n_samples"].tolist() == [2, 0, 2, 0, 1]
    assert out["worst_engines"]["unit_id"].tolist() == [3, 2, 1] and out["worst_engines"]["mae"].tolist() == [20, 3, 1]
    assert "100-125 range (20.0 cycles, 1 sample)" in out["interpretation"]


def test_singular_nouns():
    one = ea.interpret(dict(SUMMARY, n_samples=1, n_engines=1, near_failure_n=1, worst_bin_n=1))
    assert "1 sample from 1 engine:" in one and "(1 sample)" in one and "1 samples" not in one and "1 engines" not in one


def test_near_failure_denominators() -> None:
    f = frame([10, 20, 50, 60, 80], [12, 19, 52, 58, 80], unit_id=[1, 1, 2, 2, 3])
    nf = ea.near_failure_metrics(f, threshold=30)
    assert nf["threshold"] == 30
    assert nf["n_near_failure"] == 2
    assert nf["n_total_samples"] == 5
    assert nf["pct_samples_near_failure"] == 40.0
    assert nf["n_engines_near_failure"] == 1
    assert nf["n_total_engines"] == 3
    assert "2/5 samples" in nf["denominator_str"]
    assert "1/3 engines" in nf["engine_denominator_str"]


def test_cluster_errors_partition() -> None:
    f = frame([10, 20, 30, 40], [15, 20, 25, 50])
    clusters = np.array([0, 0, 1, 1])
    cdf = ea.cluster_errors(f, clusters)
    assert len(cdf) == 2
    assert cdf.loc[cdf["cluster"] == 0, "n_samples"].values[0] == 2
    assert cdf.loc[cdf["cluster"] == 1, "n_samples"].values[0] == 2
    assert cdf.loc[cdf["cluster"] == 0, "mae"].values[0] == 2.5
    assert cdf.loc[cdf["cluster"] == 1, "mae"].values[0] == 7.5


def test_cross_subset_complexity_table_generation(tmp_path) -> None:
    # Minimal results_all_subsets.csv
    res_df = pd.DataFrame([
        {"subset": "FD001", "eval_unit": "test_last_window", "model": "xgboost", "protocol": "Protocol A", "rmse": 13.02, "mae": 9.58, "r2": 0.895, "nasa_score_mean": 2.82},
        {"subset": "FD002", "eval_unit": "test_last_window", "model": "xgboost", "protocol": "Protocol A", "rmse": 13.49, "mae": 9.74, "r2": 0.901, "nasa_score_mean": 3.06},
        {"subset": "FD003", "eval_unit": "test_last_window", "model": "xgboost", "protocol": "Protocol A", "rmse": 13.45, "mae": 9.34, "r2": 0.882, "nasa_score_mean": 5.67},
        {"subset": "FD004", "eval_unit": "test_last_window", "model": "xgboost", "protocol": "Protocol A", "rmse": 15.24, "mae": 10.61, "r2": 0.874, "nasa_score_mean": 5.12},
        {"subset": "FD001", "eval_unit": "test_last_window", "model": "random_forest", "protocol": "Protocol A", "rmse": 14.45, "mae": 10.66, "r2": 0.870, "nasa_score_mean": 3.68},
        {"subset": "FD002", "eval_unit": "test_last_window", "model": "random_forest", "protocol": "Protocol A", "rmse": 14.45, "mae": 10.17, "r2": 0.887, "nasa_score_mean": 3.96},
        {"subset": "FD003", "eval_unit": "test_last_window", "model": "random_forest", "protocol": "Protocol A", "rmse": 14.36, "mae": 10.46, "r2": 0.866, "nasa_score_mean": 4.68},
        {"subset": "FD004", "eval_unit": "test_last_window", "model": "random_forest", "protocol": "Protocol A", "rmse": 15.50, "mae": 10.87, "r2": 0.870, "nasa_score_mean": 5.56},
    ])
    res_df.to_csv(tmp_path / "results_all_subsets.csv", index=False)
    out_df = ea.build_cross_subset_complexity_table(extra_dir=tmp_path)
    assert len(out_df) == 8
    assert (tmp_path / "cross_subset_complexity_matrix.csv").is_file()
    assert (tmp_path / "cross_subset_complexity_matrix.md").is_file()
