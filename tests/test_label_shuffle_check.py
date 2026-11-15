import numpy as np, pytest
from scripts import label_shuffle_check as ls
from src import config

def test_real_learns_and_shuffled_does_not(small_cfg, raw_files):
    r = ls.run_check("FD001", small_cfg, "ridge", 3)
    assert r["real_learns"] and r["shuffled_fails_to_learn"], r
    assert r["real_rmse"] < r["baseline_rmse"] < r["shuffled_rmse_mean"] * 1.1
    assert r["n_fit_engines"] + r["n_hold_engines"] == raw_files["n_train"]

def test_random_forest_also_passes(small_cfg, raw_files):
    r = ls.run_check("FD001", small_cfg, "random_forest", 2)
    assert r["real_learns"] and r["shuffled_fails_to_learn"], r

def test_detects_a_leak(small_cfg, raw_files, monkeypatch):
    # make shuffling a no-op: the "shuffled" model then equals the real one, so the check must complain
    class NoShuffle:
        def permutation(self, x):
            return np.asarray(x)
    monkeypatch.setattr(ls.np.random, "default_rng", lambda seed=None: NoShuffle())
    r = ls.run_check("FD001", small_cfg, "ridge", 2)
    assert r["shuffled_fails_to_learn"] is False

def test_bad_arguments(small_cfg, raw_files):
    with pytest.raises(ValueError, match="n_shuffles"): ls.run_check("FD001", small_cfg, "ridge", 0)
    with pytest.raises(ValueError, match="enabled"): ls.run_check("FD001", small_cfg, "lasso", 1)

def test_missing_data_exit_code_2(small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    assert ls.main([]) == 2

def test_main_ok_exit_0(small_cfg, raw_files, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    assert ls.main(["--shuffles", "2"]) == 0

def test_never_reads_test_files(small_cfg, raw_files, monkeypatch):
    from src import data_loader
    for n in ("load_test", "load_test_rul"):
        monkeypatch.setattr(data_loader, n, lambda *a, **k: (_ for _ in ()).throw(AssertionError("test data read")))
    ls.run_check("FD001", small_cfg, "ridge", 1)


def test_scores_on_held_out_engines_only(small_cfg, raw_files, monkeypatch):
    from src import data_loader
    seen = {}
    real = ls._fit_and_score
    def spy(model_name, cfg, x_fit, y_fit, x_hold, y_hold):
        seen["fit"], seen["hold"] = len(x_fit), len(x_hold)
        return real(model_name, cfg, x_fit, y_fit, x_hold, y_hold)
    monkeypatch.setattr(ls, "_fit_and_score", spy)
    ls.run_check("FD001", small_cfg, "ridge", 1)
    lengths = raw_files["train_lengths"]
    fit_ids, hold_ids = data_loader.split_engines(list(lengths), small_cfg["val_fraction"], small_cfg["seed"])
    assert seen["hold"] == sum(lengths[int(i)] for i in hold_ids)
    assert seen["fit"] == sum(lengths[int(i)] for i in fit_ids)
    assert not set(fit_ids) & set(hold_ids)


def test_real_labels_that_cannot_be_learned_are_flagged(small_cfg, raw_files, monkeypatch):
    from src import data_loader
    original = data_loader.load_train
    def noise_only(subset):
        df = original(subset)
        rng = np.random.default_rng(3)
        for c in data_loader.SENSOR_COLS:
            df[c] = rng.normal(0.0, 1.0, len(df))
        return df
    monkeypatch.setattr(data_loader, "load_train", noise_only)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    r = ls.run_check("FD001", small_cfg, "ridge", 2)
    assert r["real_learns"] is False
    assert ls.main(["--shuffles", "2"]) == 1
