"""Leakage guards: nothing the model is judged on may influence how it was built.

Sections
  A. Preprocessor: learns only from the rows it is fitted on, transforms row by row, drops sensors that are constant
     WITHIN every operating condition, and returns only unit_id, cycle, rul and sensors.
  B. Features: identifiers, cycle numbers and RUL labels can never change a feature value.
  C. Training (src/train.py): engine-disjoint pools and folds, one fresh Preprocessor per fit, early stopping on the
     validation cuts only, official evaluation files never needed, and the contract of every public function.
  D. Label-shuffle test: a model trained on shuffled labels must be no better than predicting the mean.
  E. Source scan: only evaluate.py and scripts/make_samples.py may mention the official evaluation loaders.
"""
from __future__ import annotations

import copy
import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config, data_loader, features, metrics, models, preprocessing, selection, train
from src.preprocessing import Preprocessor


# ---------------------------------------------------------------- shared helpers
@pytest.fixture()
def train_cfg(small_cfg: dict) -> dict:
    """small_cfg with room for XGBoost to stop early."""
    small_cfg["xgboost"].update(n_estimators=200, early_stopping_rounds=10)
    return small_cfg


def _pools(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """The engine ids of (cv_pool, val_pool) exactly as src/train.py splits them."""
    ids = data_loader.load_train(cfg["subset"])["unit_id"].unique()
    return data_loader.split_engines(ids, cfg["val_fraction"], cfg["seed"])


def _fit_spy(monkeypatch: pytest.MonkeyPatch) -> list[set]:
    """Record the set of engine ids passed to every Preprocessor.fit call."""
    calls: list[set] = []
    original = preprocessing.Preprocessor.fit

    def spy(self, df):
        calls.append(set(df["unit_id"].unique()))
        return original(self, df)

    monkeypatch.setattr(preprocessing.Preprocessor, "fit", spy)
    return calls


# ================================================================ A. Preprocessor
def test_preprocessor_statistics_come_only_from_the_rows_it_is_fitted_on(train_df: pd.DataFrame) -> None:
    first_ten = train_df[train_df["unit_id"] <= 10]
    pre = Preprocessor(1, 1e-6, seed=0).fit(first_ten)
    expected = first_ten[data_loader.SENSOR_COLS].mean()
    np.testing.assert_allclose(pre.cluster_stats_["mean"].iloc[0].to_numpy(), expected.to_numpy())
    everything = Preprocessor(1, 1e-6, seed=0).fit(train_df)
    assert not np.allclose(everything.cluster_stats_["mean"].iloc[0], pre.cluster_stats_["mean"].iloc[0])


def test_transform_never_changes_the_fitted_statistics(train_df: pd.DataFrame) -> None:
    pre = Preprocessor(1, 1e-6, seed=0).fit(train_df[train_df["unit_id"] <= 10])
    before = copy.deepcopy(pre.cluster_stats_)
    sensors_before = list(pre.selected_sensors_)
    odd = train_df[train_df["unit_id"] > 10].copy()
    odd[data_loader.SENSOR_COLS] = odd[data_loader.SENSOR_COLS] * 7.0 + 100.0  # a very different batch
    pre.transform(odd)
    for key in ("mean", "std"):
        pd.testing.assert_frame_equal(pre.cluster_stats_[key], before[key])
    assert pre.selected_sensors_ == sensors_before


@pytest.mark.parametrize("n_conditions", [1, 6])
def test_transform_is_row_wise_a_row_does_not_depend_on_its_batch(make_raw_files, n_conditions: int) -> None:
    subset = "FD001" if n_conditions == 1 else "FD002"
    make_raw_files(subset, n_conditions=n_conditions)
    raw = data_loader.load_train(subset)
    pre = Preprocessor(n_conditions, 1e-6, seed=0).fit(raw)
    everything = pre.transform(raw)
    for position in (0, 7, len(raw) - 1):
        alone = pre.transform(raw.iloc[[position]])
        pd.testing.assert_frame_equal(alone.reset_index(drop=True), everything.iloc[[position]].reset_index(drop=True))


def test_future_cycles_never_change_earlier_transformed_rows(train_df: pd.DataFrame) -> None:
    pre = Preprocessor(1, 1e-6, seed=0).fit(train_df)
    changed = train_df.copy()
    late = (changed["unit_id"] == 1) & (changed["cycle"] > 20)
    changed.loc[late, data_loader.SENSOR_COLS] += 1000.0
    early = (train_df["unit_id"] == 1) & (train_df["cycle"] <= 20)
    pd.testing.assert_frame_equal(pre.transform(train_df)[early], pre.transform(changed)[early])
    assert not pre.transform(train_df)[late].equals(pre.transform(changed)[late])  # and the change did show up


def test_transform_does_not_mutate_its_input(train_df: pd.DataFrame) -> None:
    pre = Preprocessor(1, 1e-6, seed=0).fit(train_df)
    snapshot = train_df.copy(deep=True)
    pre.transform(train_df)
    pd.testing.assert_frame_equal(train_df, snapshot)


def test_output_has_only_identifiers_label_and_selected_sensors(train_df: pd.DataFrame) -> None:
    pre = Preprocessor(1, 1e-6, seed=0).fit(train_df)
    with_rul = pre.transform(data_loader.add_rul(train_df, cap=30))
    assert list(with_rul.columns) == ["unit_id", "cycle", "rul"] + pre.selected_sensors_
    without_rul = pre.transform(train_df)
    assert list(without_rul.columns) == ["unit_id", "cycle"] + pre.selected_sensors_
    assert not set(data_loader.SETTING_COLS) & set(without_rul.columns)  # settings are not features


def test_constant_sensors_are_dropped_and_real_ones_kept(make_raw_files) -> None:
    info = make_raw_files("FD001")
    pre = Preprocessor(1, 1e-6, seed=0).fit(data_loader.load_train("FD001"))
    assert not set(info["constant_sensors"]) & set(pre.selected_sensors_)
    assert set(info["degrading_sensors"]) <= set(pre.selected_sensors_)


def test_sensors_constant_within_each_condition_are_dropped_even_when_the_condition_moves_them(make_raw_files) -> None:
    """With 6 conditions the 'constant' sensors still differ BETWEEN conditions, so a global std would keep them."""
    info = make_raw_files("FD002", n_conditions=6)
    raw = data_loader.load_train("FD002")
    constant = info["constant_sensors"]
    assert (raw[constant].std() > 1.0).all()  # the trap: globally these sensors look very variable
    pre = Preprocessor(6, 1e-6, seed=0).fit(raw)
    assert not set(constant) & set(pre.selected_sensors_)
    assert set(info["degrading_sensors"]) <= set(pre.selected_sensors_)


@pytest.mark.parametrize("n_conditions", [1, 6])
def test_training_data_is_standardised_within_each_cluster(make_raw_files, n_conditions: int) -> None:
    subset = "FD001" if n_conditions == 1 else "FD002"
    make_raw_files(subset, n_conditions=n_conditions)
    raw = data_loader.load_train(subset)
    pre = Preprocessor(n_conditions, 1e-6, seed=0).fit(raw)
    z = pre.transform(raw)[pre.selected_sensors_]
    labels = np.zeros(len(raw), dtype=int) if pre.kmeans_ is None else pre.kmeans_.predict(
        pre.settings_scaler_.transform(raw[data_loader.SETTING_COLS].to_numpy()))
    assert len(set(labels)) == n_conditions
    for cluster in range(n_conditions):
        block = z[labels == cluster]
        np.testing.assert_allclose(block.mean().to_numpy(), 0.0, atol=1e-8)
        np.testing.assert_allclose(block.std(ddof=0).to_numpy(), 1.0, atol=1e-8)


def test_preprocessor_input_validation(train_df: pd.DataFrame) -> None:
    with pytest.raises(preprocessing.NotFittedError):
        Preprocessor(1, 1e-6, seed=0).transform(train_df)
    with pytest.raises(ValueError, match="missing required column"):
        Preprocessor(1, 1e-6, seed=0).fit(train_df.drop(columns=["sensor_2"]))
    with pytest.raises(ValueError, match="n_clusters"):
        Preprocessor(0, 1e-6, seed=0)
    pre = Preprocessor(1, 1e-6, seed=0).fit(train_df)
    with pytest.raises(ValueError, match="empty"):
        pre.transform(train_df.iloc[:0])


# ================================================================ B. Features cannot see ids, cycles or labels
def _prepared(train_df: pd.DataFrame):
    labelled = data_loader.add_rul(train_df, cap=30)
    pre = Preprocessor(1, 1e-6, seed=0).fit(labelled)
    return pre.transform(labelled), pre.selected_sensors_


def test_feature_values_ignore_the_rul_labels(train_df: pd.DataFrame) -> None:
    frame, cols = _prepared(train_df)
    x_a, _, _, _ = features.build_dataset(frame, cols, 8, flat=True)
    shuffled = frame.assign(rul=np.random.default_rng(0).permutation(frame["rul"].to_numpy()))
    x_b, _, _, _ = features.build_dataset(shuffled, cols, 8, flat=True)
    np.testing.assert_array_equal(x_a, x_b)


def test_feature_values_ignore_engine_numbers_and_cycle_offsets(train_df: pd.DataFrame) -> None:
    frame, cols = _prepared(train_df)
    x_a, _, _, _ = features.build_dataset(frame, cols, 8, flat=True)
    renumbered = frame.assign(unit_id=frame["unit_id"] * 7 + 1000, cycle=frame["cycle"] + 500)
    x_b, _, _, _ = features.build_dataset(renumbered, cols, 8, flat=True)
    np.testing.assert_array_equal(x_a, x_b)  # age and identity cannot leak in through the numbers


@pytest.mark.parametrize("flat", [True, False])
def test_feature_names_are_only_selected_sensor_statistics(train_df: pd.DataFrame, flat: bool) -> None:
    frame, cols = _prepared(train_df)
    _, _, _, names = features.build_dataset(frame, cols, 8, flat=flat)
    assert all(name.startswith("sensor_") for name in names)
    assert not any(word in name for name in names for word in ("unit_id", "cycle", "rul", "setting"))


# ================================================================ C. Training pipeline
def test_the_two_pools_are_engine_disjoint_and_complete(train_cfg: dict, raw_files: dict) -> None:
    cv_ids, val_ids = _pools(train_cfg)
    assert not set(cv_ids) & set(val_ids)
    assert set(cv_ids) | set(val_ids) == set(range(1, raw_files["n_train"] + 1))
    again = _pools(train_cfg)
    assert list(again[0]) == list(cv_ids) and list(again[1]) == list(val_ids)  # deterministic


def test_selection_trains_on_cv_pool_and_evaluates_only_val_pool(train_cfg: dict, raw_files: dict, monkeypatch) -> None:
    calls = _fit_spy(monkeypatch)
    out = train.select_on_validation_pool("FD001", "ridge", train_cfg)
    cv_ids, val_ids = _pools(train_cfg)
    assert calls == [set(cv_ids)]  # one fresh fit, on cv_pool engines only
    assert set(out["val_window_df"]["unit_id"]) == set(val_ids)
    assert set(out["val_cut_df"]["unit_id"]) <= set(val_ids)
    assert (out["n_cv_pool_engines"], out["n_val_pool_engines"]) == (len(cv_ids), len(val_ids))


def test_every_cv_fold_fits_a_fresh_preprocessor_on_its_own_training_engines(train_cfg: dict, raw_files: dict,
                                                                              monkeypatch) -> None:
    calls = _fit_spy(monkeypatch)
    train.run_cv("FD001", "ridge", train_cfg)
    cv_ids, val_ids = _pools(train_cfg)
    assert len(calls) == train_cfg["cv_folds"]
    for fitted_on in calls:
        assert fitted_on < set(cv_ids)  # a strict subset of cv_pool: the held-out engines are excluded
        assert not fitted_on & set(val_ids)  # and val_pool is never seen
    assert len({frozenset(c) for c in calls}) == train_cfg["cv_folds"]  # a different training set per fold
    assert set().union(*calls) == set(cv_ids)


def test_oof_predictions_cover_each_cv_pool_engine_exactly_once_and_no_val_engine(train_cfg: dict,
                                                                                   raw_files: dict) -> None:
    summary, oof_windows, oof_cuts = train.run_cv("FD001", "random_forest", train_cfg)
    cv_ids, val_ids = _pools(train_cfg)
    assert set(oof_windows["unit_id"]) == set(cv_ids)
    assert not set(oof_windows["unit_id"]) & set(val_ids)
    assert not oof_windows.duplicated(["unit_id", "cycle"]).any()
    assert set(oof_cuts["unit_id"]) <= set(cv_ids)
    assert len(summary["cv_cut_rmse_folds"]) == len(summary["cv_window_rmse_folds"]) == train_cfg["cv_folds"]
    with pytest.raises(ValueError, match="Deep"):
        train.run_cv("FD001", "deep_cnn", train_cfg)


def test_fold_spread_is_the_sample_standard_deviation_over_folds(train_cfg: dict, raw_files: dict) -> None:
    summary, _, _ = train.run_cv("FD001", "ridge", train_cfg)
    np.testing.assert_allclose(summary["cv_cut_rmse_std"], np.std(summary["cv_cut_rmse_folds"], ddof=1))
    np.testing.assert_allclose(summary["cv_window_rmse_std"], np.std(summary["cv_window_rmse_folds"], ddof=1))
    np.testing.assert_allclose(summary["cv_cut_rmse_mean"], np.mean(summary["cv_cut_rmse_folds"]))


def test_early_stopping_evaluation_set_is_exactly_the_validation_cuts(train_cfg: dict, raw_files: dict,
                                                                       monkeypatch) -> None:
    seen: dict = {}
    original = models.fit_model

    def spy(model, x, y, x_val=None, y_val=None):
        seen["n"] = None if x_val is None else len(x_val)
        return original(model, x, y, x_val, y_val)

    monkeypatch.setattr(models, "fit_model", spy)
    out = train.select_on_validation_pool("FD001", "xgboost", train_cfg)
    assert seen["n"] == len(out["val_cut_df"])  # the cut windows ...
    assert seen["n"] < len(out["val_window_df"])  # ... and not every validation window


def test_early_stopping_without_cuts_is_refused(train_cfg: dict, raw_files: dict) -> None:
    raw = data_loader.load_train("FD001")
    with pytest.raises(ValueError, match="early_stop_cuts"):
        train.fit_fold(raw[raw["unit_id"] <= 12], raw[raw["unit_id"] > 12], "xgboost", train_cfg, early_stopping=True)


def test_best_tree_count_is_best_iteration_plus_one_and_is_reused_by_the_final_model(train_cfg: dict, raw_files: dict,
                                                                                      monkeypatch) -> None:
    captured: dict = {}
    original = models.fit_model

    def spy(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        captured["model"] = model
        return result

    monkeypatch.setattr(models, "fit_model", spy)
    trees = train.select_on_validation_pool("FD001", "xgboost", train_cfg)["best_n_estimators"]
    assert trees == captured["model"].best_iteration + 1
    path = train.train_final("FD001", "xgboost", train_cfg, n_estimators=trees)
    artifact = joblib.load(path)
    assert artifact["trained_n_estimators_or_epochs"] == trees == artifact["model"].n_estimators


def test_final_model_fits_one_fresh_preprocessor_on_all_training_engines(train_cfg: dict, raw_files: dict,
                                                                          monkeypatch) -> None:
    calls = _fit_spy(monkeypatch)
    path = train.train_final("FD001", "ridge", train_cfg)
    assert calls == [set(range(1, raw_files["n_train"] + 1))]
    assert path == config.MODELS_DIR / "FD001" / "ridge.joblib"


def test_saved_artifact_features_are_only_informative_sensors(train_cfg: dict, raw_files: dict) -> None:
    artifact = joblib.load(train.train_final("FD001", "ridge", train_cfg))
    assert artifact["feature_cols"] == artifact["preprocessor"].selected_sensors_
    assert all(col in data_loader.SENSOR_COLS for col in artifact["feature_cols"])
    assert not set(raw_files["constant_sensors"]) & set(artifact["feature_cols"])
    assert {"model", "preprocessor", "feature_cols", "feature_names", "window_size", "rul_cap", "subset",
            "model_name", "deep", "flat", "trained_n_estimators_or_epochs", "versions"} <= set(artifact)
    assert (artifact["window_size"], artifact["rul_cap"], artifact["subset"]) == (8, 30, "FD001")


def test_validation_tables_hold_capped_truth_clipped_predictions_and_correct_uncapped_truth(train_cfg: dict,
                                                                                            raw_files: dict) -> None:
    out = train.select_on_validation_pool("FD001", "ridge", train_cfg)
    raw = data_loader.load_train("FD001")
    lengths = raw.groupby("unit_id")["cycle"].max()
    for frame in (out["val_window_df"], out["val_cut_df"]):
        assert list(frame.columns) == ["unit_id", "cycle", "y_true", "y_true_uncapped", "y_pred_raw", "y_pred"]
        uncapped = frame["unit_id"].map(lengths) - frame["cycle"]
        np.testing.assert_array_equal(frame["y_true_uncapped"], uncapped)
        np.testing.assert_array_equal(frame["y_true"], np.minimum(uncapped, train_cfg["rul_cap"]))
        np.testing.assert_array_equal(frame["y_pred"], np.clip(frame["y_pred_raw"], 0, train_cfg["rul_cap"]))
    assert (out["val_cut_df"]["y_true_uncapped"] >= 1).all()  # cuts never sit at the failure cycle
    assert len(out["val_cut_df"]) < len(out["val_window_df"])


def test_selection_is_reproducible(train_cfg: dict, raw_files: dict) -> None:
    first = train.select_on_validation_pool("FD001", "random_forest", train_cfg)["val_cut_df"]
    second = train.select_on_validation_pool("FD001", "random_forest", train_cfg)["val_cut_df"]
    pd.testing.assert_frame_equal(first, second)


def test_training_never_needs_the_official_evaluation_files(train_cfg: dict, raw_files: dict, monkeypatch) -> None:
    """Delete the evaluation files and make their loaders explode: training must not notice."""
    (config.RAW_DIR / "test_FD001.txt").unlink()
    (config.RAW_DIR / "RUL_FD001.txt").unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("training touched the official evaluation data")

    monkeypatch.setattr(data_loader, "load_test", forbidden)
    monkeypatch.setattr(data_loader, "load_test_rul", forbidden)
    summary = train.train_model("FD001", "ridge", train_cfg)
    assert np.isfinite(summary["val_cut_rmse"])
    assert selection.rank_models("FD001", {**train_cfg, "models": ["ridge"]}).shape[0] == 1


def test_train_model_writes_every_per_model_file(train_cfg: dict, raw_files: dict) -> None:
    for name in ("ridge", "xgboost", "dummy_mean"):
        train.train_model("FD001", name, train_cfg)
    files = {path.name for path in config.METRICS_DIR.iterdir()}
    for stem in ("val_window", "val_cut", "oof_window", "oof_cut"):
        assert f"{stem}_FD001_ridge.csv" in files
    assert {"cv_summary_FD001_ridge.json", "run_metadata_FD001_ridge.json", "cv_summary_FD001_dummy_mean.json"} <= files
    summary = json.loads((config.METRICS_DIR / "cv_summary_FD001_ridge.json").read_text())
    assert {"val_cut_rmse", "val_window_rmse", "cv_cut_rmse_mean", "cv_cut_rmse_std", "val_metrics_note"} <= set(summary)
    oof = pd.read_csv(config.METRICS_DIR / "oof_cut_FD001_ridge.csv")
    assert list(oof.columns) == ["unit_id", "cycle", "y_true", "y_true_uncapped", "y_pred_raw", "y_pred"]


def test_the_dummy_reference_is_trained_but_never_ranked(train_cfg: dict, raw_files: dict) -> None:
    for name in ("ridge", "dummy_mean"):
        train.train_model("FD001", name, train_cfg)
    assert (config.MODELS_DIR / "FD001" / "dummy_mean.joblib").exists()
    ranking = selection.rank_models("FD001", {**train_cfg, "models": ["ridge", "dummy_mean"]})
    assert list(ranking["model"]) == ["ridge"]


def test_tuning_is_seeded_and_does_not_change_the_callers_config(train_cfg: dict, raw_files: dict) -> None:
    train_cfg["tuning"].update(enabled=True, n_iter=3)
    train_cfg["tuning"]["grid"]["ridge"] = {"alpha": [0.01, 1.0, 100.0, 1000.0]}
    before = copy.deepcopy(train_cfg)
    first, tuned = train.tune_model("FD001", "ridge", train_cfg)
    second, _ = train.tune_model("FD001", "ridge", train_cfg)
    assert first == second and tuned["ridge"]["alpha"] == first["alpha"]
    assert train_cfg == before
    assert train.train_model("FD001", "ridge", train_cfg)["best_params"] == first


def test_candidate_params_returns_the_whole_grid_or_a_seeded_sample() -> None:
    grid = {"a": [1, 2], "b": [10, 20, 30]}
    assert len(train._candidate_params(grid, n_iter=20, seed=0)) == 6  # grid smaller than n_iter: all of it
    sample = train._candidate_params(grid, n_iter=4, seed=0)
    assert len(sample) == 4 and sample == train._candidate_params(grid, n_iter=4, seed=0)
    assert len({tuple(sorted(c.items())) for c in sample}) == 4  # no repeats


def test_deep_model_path_trains_and_saves_without_cross_validation(train_cfg: dict, raw_files: dict) -> None:
    pytest.importorskip("torch")
    train_cfg["deep"].update(enabled=True, type="cnn", epochs=3, patience=2, batch_size=64)
    summary = train.train_model("FD001", "deep_cnn", train_cfg)
    assert 1 <= summary["best_epochs"] <= 3
    assert all(summary[key] is None for key in train.CV_KEYS)  # deep models are not cross-validated
    artifact = joblib.load(config.MODELS_DIR / "FD001" / "deep_cnn.joblib")
    assert artifact["deep"] is True and artifact["flat"] is False
    assert artifact["trained_n_estimators_or_epochs"] == summary["best_epochs"]


def test_main_trains_models_and_reference_and_picks_a_default(train_cfg: dict, raw_files: dict, monkeypatch) -> None:
    train_cfg["models"] = ["ridge", "random_forest"]
    monkeypatch.setattr(config, "load_config", lambda path=None: train_cfg)
    train.main()
    for name in ("ridge", "random_forest", "dummy_mean"):
        assert (config.MODELS_DIR / "FD001" / f"{name}.joblib").exists()
    assert selection.default_model_name("FD001", train_cfg) in ("ridge", "random_forest")


def test_main_skips_the_deep_model_when_it_cannot_run(train_cfg: dict, raw_files: dict, monkeypatch) -> None:
    train_cfg.update(models=["ridge"])
    train_cfg["deep"]["enabled"] = True
    monkeypatch.setattr(config, "load_config", lambda path=None: train_cfg)
    monkeypatch.setattr(train, "deep_skip_reason", lambda cfg: "PyTorch is not installed")
    train.main()
    assert (config.MODELS_DIR / "FD001" / "ridge.joblib").exists()
    assert not (config.MODELS_DIR / "FD001" / "deep_cnn.joblib").exists()


def test_main_without_data_exits_with_a_readable_message(small_cfg: dict, monkeypatch) -> None:
    monkeypatch.setattr(config, "load_config", lambda path=None: small_cfg)
    with pytest.raises(SystemExit):
        train.main()


# ================================================================ D. Label-shuffle test
def _split_windows(cfg: dict):
    """Windowed features for cv_pool (train) and val_pool (judge) with a Preprocessor fitted on cv_pool only."""
    raw = data_loader.add_rul(data_loader.load_train(cfg["subset"]), cfg["rul_cap"])
    cv_ids, val_ids = _pools(cfg)
    cv, val = raw[raw["unit_id"].isin(cv_ids)], raw[raw["unit_id"].isin(val_ids)]
    pre = Preprocessor(1, cfg["constant_std_threshold"], cfg["seed"]).fit(cv)
    cols = pre.selected_sensors_
    x_cv, y_cv, _, _ = features.build_dataset(pre.transform(cv), cols, cfg["window_size"], flat=True)
    x_val, y_val, _, _ = features.build_dataset(pre.transform(val), cols, cfg["window_size"], flat=True)
    return x_cv, y_cv, x_val, y_val


def _val_rmse(name: str, cfg: dict, x_cv, y_cv, x_val, y_val) -> float:
    model = models.get_model(name, cfg)
    models.fit_model(model, x_cv, y_cv)
    return metrics.rmse(y_val, np.clip(model.predict(x_val), 0, cfg["rul_cap"]))


@pytest.mark.parametrize("name", ["ridge", "random_forest"])
def test_label_shuffle_a_model_with_scrambled_labels_is_no_better_than_the_mean(train_cfg: dict, raw_files: dict,
                                                                                  name: str) -> None:
    x_cv, y_cv, x_val, y_val = _split_windows(train_cfg)
    dummy = _val_rmse("dummy_mean", train_cfg, x_cv, y_cv, x_val, y_val)
    real = _val_rmse(name, train_cfg, x_cv, y_cv, x_val, y_val)
    scrambled = _val_rmse(name, train_cfg, x_cv, np.random.default_rng(7).permutation(y_cv), x_val, y_val)
    assert real < 0.6 * dummy  # the pipeline does learn real signal (so the shuffle test can detect leaks) ...
    assert scrambled > 0.9 * dummy  # ... and with the signal destroyed, the advantage vanishes


# ================================================================ E. Source scan (rule R4)
def _python_files(folder: str) -> list:
    root = config.PROJECT_ROOT / folder
    return sorted(root.rglob("*.py")) if root.exists() else []


def test_only_evaluate_and_make_samples_may_mention_the_official_evaluation_loaders() -> None:
    allowed = {config.PROJECT_ROOT / "src" / "data_loader.py",  # defines them
               config.PROJECT_ROOT / "src" / "evaluate.py",
               config.PROJECT_ROOT / "scripts" / "make_samples.py"}
    scanned = _python_files("src") + _python_files("scripts") + _python_files("app")
    assert len(scanned) >= 5  # the scan really found the project files
    offenders = [str(path.relative_to(config.PROJECT_ROOT)) for path in scanned
                 if path not in allowed and re.search(r"load_test", path.read_text(encoding="utf-8"))]
    assert offenders == [], f"These files must not touch the official evaluation data: {offenders}"


def test_dashboard_never_names_official_evaluation_files_or_loaders() -> None:
    app_files = _python_files("app")
    assert len(app_files) >= 1
    for path in app_files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"load_test|load_test_rul|test_FD|RUL_FD", text), (
            f"Dashboard file {path.name} must not mention official evaluation loaders or file names"
        )


def test_dashboard_imports_strictly_allowed_src_modules() -> None:
    import ast
    allowed_src_modules = {"config", "predict", "selection", "data_loader"}
    app_files = _python_files("app")
    assert len(app_files) >= 1
    for path in app_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "src":
                imported_names = {a.name for a in node.names}
                unallowed = imported_names - allowed_src_modules
                assert not unallowed, f"Dashboard imports disallowed src modules: {unallowed}"


@pytest.mark.parametrize("module", ["train.py", "selection.py", "preprocessing.py", "features.py"])
def test_training_side_modules_never_name_evaluation_files_or_prediction_tables(module: str) -> None:
    text = (config.PROJECT_ROOT / "src" / module).read_text(encoding="utf-8")
    assert not re.search(r"load_test|test_predictions|test_FD|RUL_FD", text)
