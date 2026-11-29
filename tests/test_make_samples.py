"""Tests for scripts/make_samples.py: the synthetic source never touches test data; the test source needs evaluation."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import make_samples
from src import config, data_loader, predict


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A fake project root, so sample files and the manifest are written into tmp_path."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(config, "PROJECT_ROOT", root)
    return root


@pytest.fixture()
def data(project, make_raw_files, small_cfg):
    return make_raw_files("FD001", n_train=20, n_test=6)


def _manifest(project) -> dict:
    return json.loads((project / "app" / "sample_data" / "samples_manifest.json").read_text())


def _sample_files(project) -> list[str]:
    folder = project / "app" / "sample_data"
    return sorted(p.name for p in folder.glob("*.csv")) if folder.exists() else []


def _mark_evaluation_complete(cfg) -> None:
    for name in config.enabled_models(cfg):
        (config.METRICS_DIR / f"test_predictions_{cfg['subset']}_{name}.csv").write_text("unit_id\n")


def _forbid_test_data(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("the official test data was read")
    monkeypatch.setattr(data_loader, "load_test", boom)
    monkeypatch.setattr(data_loader, "load_test_rul", boom)


# ---------------------------------------------------------------- synthetic source
def test_synthetic_makes_valid_truncated_noisy_training_engines(project, data, small_cfg):
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=3)
    assert len(entries) == 3
    train = data_loader.load_train("FD001")
    stds = train[data_loader.SENSOR_COLS].std(ddof=0)
    for entry in entries:
        frame = pd.read_csv(project / "app" / "sample_data" / entry["file"])
        assert list(frame.columns) == data_loader.ALL_COLS
        engine = train[train["unit_id"] == entry["unit_id"]]
        length = len(engine)
        cut = len(frame)
        assert entry["n_cycles"] == cut
        assert min(small_cfg["cut_min_history"], length - 1) <= cut <= length - 1  # still running: stops before failure
        assert list(frame["cycle"]) == list(range(1, cut + 1))
        original = engine.iloc[:cut].reset_index(drop=True)
        for column in ["unit_id", "cycle", *data_loader.SETTING_COLS]:  # only the sensors get noise
            np.testing.assert_allclose(frame[column], original[column])
        diff = (frame[data_loader.SENSOR_COLS] - original[data_loader.SENSOR_COLS]).abs()
        assert diff.to_numpy().max() > 0  # there IS noise
        assert (diff <= 6 * 0.015 * stds + 1e-4).all().all()  # and it is small (1.5% of each sensor's std)
        assert entry["source"] == "synthetic" and entry["note"].startswith("SYNTHETIC: interface demo only")


def test_synthetic_noise_has_the_requested_size(project, data, small_cfg):
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=10, noise_fraction=0.02)
    train = data_loader.load_train("FD001")
    stds = train[data_loader.SENSOR_COLS].std(ddof=0)
    moving = list(stds.index[stds > 0])  # a sensor that never changes has std 0, so it gets no noise either
    assert len(moving) >= 15
    ratios = []
    for entry in entries:
        frame = pd.read_csv(project / "app" / "sample_data" / entry["file"])
        original = train[train["unit_id"] == entry["unit_id"]].iloc[:len(frame)].reset_index(drop=True)
        diff = frame[moving] - original[moving]
        ratios.append((diff / stds[moving]).to_numpy().ravel())
    spread = np.concatenate(ratios).std()
    assert spread == pytest.approx(0.02, rel=0.15)
    assert abs(np.concatenate(ratios).mean()) < 0.005


def test_zero_noise_gives_an_exact_truncated_copy(project, data, small_cfg):
    entry = make_samples.make_synthetic_samples("FD001", small_cfg, n=1, noise_fraction=0.0)[0]
    frame = pd.read_csv(project / "app" / "sample_data" / entry["file"])
    train = data_loader.load_train("FD001")
    original = train[train["unit_id"] == entry["unit_id"]].iloc[:len(frame)].reset_index(drop=True)
    np.testing.assert_allclose(frame.to_numpy(), original[data_loader.ALL_COLS].to_numpy(), atol=1e-4)


def test_synthetic_never_reads_test_data(project, data, small_cfg, monkeypatch):
    for path in config.RAW_DIR.glob("test_*"):
        path.unlink()
    for path in config.RAW_DIR.glob("RUL_*"):
        path.unlink()
    _forbid_test_data(monkeypatch)
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=2)
    assert len(entries) == 2
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    make_samples.main(["--source", "synthetic", "--n", "2"])  # the whole command, with the test loaders booby-trapped


def test_synthetic_manifest_has_no_true_rul(project, data, small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    make_samples.main(["--n", "3"])  # synthetic is the default source
    manifest = _manifest(project)
    assert len(manifest["samples"]) == 3
    for entry in manifest["samples"]:
        assert "rul" not in json.dumps(entry).lower()  # neither a key nor a value mentions RUL
        assert entry["note"] == make_samples.SYNTHETIC_NOTE
        assert entry["source"] == "synthetic"


def test_synthetic_files_pass_the_apps_own_reader(project, data, small_cfg):
    for entry in make_samples.make_synthetic_samples("FD001", small_cfg, n=2):
        frame = predict.read_engine_csv(project / "app" / "sample_data" / entry["file"])
        assert frame["unit_id"].nunique() == 1 and len(frame) == entry["n_cycles"]


def test_synthetic_is_reproducible_and_seed_matters(project, data, small_cfg):
    first = make_samples.make_synthetic_samples("FD001", small_cfg, n=3, seed=7)
    text = {e["file"]: (project / "app" / "sample_data" / e["file"]).read_text() for e in first}
    again = make_samples.make_synthetic_samples("FD001", small_cfg, n=3, seed=7)
    assert first == again
    assert all((project / "app" / "sample_data" / e["file"]).read_text() == text[e["file"]] for e in again)
    other = make_samples.make_synthetic_samples("FD001", small_cfg, n=3, seed=8)
    assert [e["unit_id"] for e in other] != [e["unit_id"] for e in first] or \
        any((project / "app" / "sample_data" / e["file"]).read_text() != text.get(e["file"]) for e in other)


def test_synthetic_default_seed_comes_from_config(project, data, small_cfg):
    entry = make_samples.make_synthetic_samples("FD001", small_cfg, n=1)[0]
    assert entry["seed"] == small_cfg["seed"]


def test_synthetic_engines_are_distinct(project, data, small_cfg):
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=8)
    assert len({e["unit_id"] for e in entries}) == 8 == len(_sample_files(project))


def test_asking_for_more_engines_than_exist_warns(project, data, small_cfg, caplog):
    with caplog.at_level(logging.WARNING):
        entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=50)
    assert len(entries) == 20 and "Only 20 synthetic" in caplog.text


@pytest.mark.parametrize("bad", [0, -1])
def test_bad_n_is_rejected(project, data, small_cfg, bad):
    with pytest.raises(ValueError):
        make_samples.make_synthetic_samples("FD001", small_cfg, n=bad)
    with pytest.raises(ValueError):
        make_samples.make_test_samples("FD001", small_cfg, n=bad)


def test_negative_noise_is_rejected(project, data, small_cfg):
    with pytest.raises(ValueError):
        make_samples.make_synthetic_samples("FD001", small_cfg, n=1, noise_fraction=-0.1)


# ---------------------------------------------------------------- test source: only after evaluation
def test_test_source_refuses_before_evaluation(project, data, small_cfg, monkeypatch):
    _forbid_test_data(monkeypatch)  # the refusal must come BEFORE any test file is read
    with pytest.raises(RuntimeError, match=r"python -m src\.evaluate"):
        make_samples.make_test_samples("FD001", small_cfg, n=2)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with pytest.raises(SystemExit) as stop:
        make_samples.main(["--source", "test"])
    assert "EVERY enabled model" in str(stop.value)
    assert _sample_files(project) == [] and not (project / "app" / "sample_data" / "samples_manifest.json").exists()


def test_test_source_refuses_when_one_model_is_missing(project, data, small_cfg, monkeypatch):
    _mark_evaluation_complete(small_cfg)
    victim = config.enabled_models(small_cfg)[-1]
    (config.METRICS_DIR / f"test_predictions_FD001_{victim}.csv").unlink()
    _forbid_test_data(monkeypatch)
    with pytest.raises(RuntimeError):
        make_samples.make_test_samples("FD001", small_cfg, n=2)


def test_reference_model_predictions_are_not_required(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)  # only the enabled models, not dummy_mean
    assert len(make_samples.make_test_samples("FD001", small_cfg, n=2)) == 2


def test_test_source_writes_engines_with_their_true_rul(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)
    before = sorted(p.name for p in config.METRICS_DIR.iterdir())
    entries = make_samples.make_test_samples("FD001", small_cfg, n=4)
    assert [e["unit_id"] for e in entries] == sorted(e["unit_id"] for e in entries) and len(entries) == 4
    test_df = data_loader.load_test("FD001")
    for entry in entries:
        truth = data["test_rul"][entry["unit_id"] - 1]  # RUL file line i belongs to test engine i
        assert entry["rul_true_uncapped"] == truth
        assert entry["rul_true_capped"] == min(truth, small_cfg["rul_cap"])
        assert entry["rul_cap"] == small_cfg["rul_cap"]
        assert entry["source"] == "official_test" and entry["note"] == "demo only"
        frame = pd.read_csv(project / "app" / "sample_data" / entry["file"])
        engine = test_df[test_df["unit_id"] == entry["unit_id"]]
        assert list(frame.columns) == data_loader.ALL_COLS and len(frame) == entry["n_cycles"] == len(engine)
        np.testing.assert_allclose(frame.to_numpy(), engine[data_loader.ALL_COLS].to_numpy(), atol=1e-6)
    assert sorted(p.name for p in config.METRICS_DIR.iterdir()) == before  # it writes no metrics


def test_capped_truth_for_an_engine_above_the_cap(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)
    entries = make_samples.make_test_samples("FD001", small_cfg, n=6)  # all 6 engines
    above = [e for e in entries if e["rul_true_uncapped"] > small_cfg["rul_cap"]]
    assert above, "the fixture has an engine whose true RUL is above the cap"
    assert all(e["rul_true_capped"] == small_cfg["rul_cap"] for e in above)


def test_test_engine_choice_is_random_not_by_prediction(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)
    a = make_samples.make_test_samples("FD001", small_cfg, n=3, seed=1)
    for name in config.enabled_models(small_cfg):  # change the prediction files completely
        (config.METRICS_DIR / f"test_predictions_FD001_{name}.csv").write_text("unit_id,rul_pred\n1,999\n")
    assert make_samples.make_test_samples("FD001", small_cfg, n=3, seed=1) == a
    chosen = {tuple(e["unit_id"] for e in make_samples.make_test_samples("FD001", small_cfg, n=3, seed=s)) for s in range(12)}
    assert len(chosen) > 1


def test_asking_for_more_test_engines_than_exist(project, data, small_cfg, caplog):
    _mark_evaluation_complete(small_cfg)
    with caplog.at_level(logging.WARNING):
        assert len(make_samples.make_test_samples("FD001", small_cfg, n=50)) == 6
    assert "only 6 engines" in caplog.text


# ---------------------------------------------------------------- the manifest
def test_manifest_keeps_other_sources_and_subsets(project, make_raw_files, small_cfg):
    make_raw_files("FD001")
    make_raw_files("FD003")
    _mark_evaluation_complete(small_cfg)
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=2)
    make_samples.update_manifest(entries, "synthetic", "FD001")
    entries = make_samples.make_test_samples("FD001", small_cfg, n=2)
    make_samples.update_manifest(entries, "official_test", "FD001")
    entries = make_samples.make_synthetic_samples("FD003", small_cfg, n=1)
    make_samples.update_manifest(entries, "synthetic", "FD003")
    kinds = sorted((e["source"], e["subset"]) for e in _manifest(project)["samples"])
    assert kinds == [("official_test", "FD001")] * 2 + [("synthetic", "FD001")] * 2 + [("synthetic", "FD003")]


def test_rerunning_replaces_only_that_sources_samples_and_removes_stale_files(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)
    make_samples.update_manifest(make_samples.make_test_samples("FD001", small_cfg, n=2), "official_test", "FD001")
    first = make_samples.make_synthetic_samples("FD001", small_cfg, n=4, seed=1)
    make_samples.update_manifest(first, "synthetic", "FD001")
    second = make_samples.make_synthetic_samples("FD001", small_cfg, n=2, seed=2)
    make_samples.update_manifest(second, "synthetic", "FD001")
    listed = {e["file"] for e in _manifest(project)["samples"]}
    assert listed == set(_sample_files(project))  # no orphan CSV, none missing
    assert sum(e["source"] == "synthetic" for e in _manifest(project)["samples"]) == 2
    assert sum(e["source"] == "official_test" for e in _manifest(project)["samples"]) == 2


def test_a_corrupt_manifest_is_replaced_with_a_warning(project, data, small_cfg, caplog):
    folder = project / "app" / "sample_data"
    folder.mkdir(parents=True)
    (folder / "samples_manifest.json").write_text("{not json")
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=1)
    with caplog.at_level(logging.WARNING):
        make_samples.update_manifest(entries, "synthetic", "FD001")
    assert "could not be read" in caplog.text and len(_manifest(project)["samples"]) == 1


@pytest.mark.parametrize("content", ['{"samples": 5}', '{"other": []}', '{"samples": [1, 2]}', "[]"])
def test_a_manifest_with_the_wrong_shape_is_replaced(project, data, small_cfg, content):
    folder = project / "app" / "sample_data"
    folder.mkdir(parents=True)
    (folder / "samples_manifest.json").write_text(content)
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=1)
    make_samples.update_manifest(entries, "synthetic", "FD001")
    assert _manifest(project)["samples"] == entries


def test_replacing_never_deletes_outside_the_sample_folder(project, data, small_cfg):
    folder = project / "app" / "sample_data"
    folder.mkdir(parents=True)
    outside = project / "app" / "precious.txt"
    outside.write_text("keep me")
    old = {"file": "../precious.txt", "source": "synthetic", "subset": "FD001"}
    (folder / "samples_manifest.json").write_text(json.dumps({"samples": [old]}))
    make_samples.update_manifest([], "synthetic", "FD001")
    assert outside.read_text() == "keep me"


def test_whole_numbers_are_written_as_integers(project, data, small_cfg):
    _mark_evaluation_complete(small_cfg)
    entry = make_samples.make_test_samples("FD001", small_cfg, n=1)[0]
    assert isinstance(entry["rul_true_uncapped"], int) and isinstance(entry["rul_cap"], int)
    assert make_samples._number(2.5) == 2.5 and isinstance(make_samples._number(3.0), int)


# ---------------------------------------------------------------- the command line
def test_main_defaults_to_synthetic_for_the_configured_subset(project, data, small_cfg, monkeypatch, caplog):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with caplog.at_level(logging.INFO):
        make_samples.main([])
    assert len(_sample_files(project)) == make_samples.DEFAULT_N
    assert "SYNTHETIC: interface demo only, not an accuracy demonstration" in caplog.text


def test_main_test_source_end_to_end(project, data, small_cfg, monkeypatch, caplog):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    _mark_evaluation_complete(small_cfg)
    with caplog.at_level(logging.INFO):
        make_samples.main(["--source", "test", "--n", "2"])
    assert [e["source"] for e in _manifest(project)["samples"]] == ["official_test"] * 2
    assert "OFFICIAL test engines" in caplog.text


def test_main_subset_and_seed_options(project, make_raw_files, small_cfg, monkeypatch):
    make_raw_files("FD003")
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    make_samples.main(["--subset", "FD003", "--n", "1", "--seed", "5"])
    entry = _manifest(project)["samples"][0]
    assert entry["subset"] == "FD003" and entry["seed"] == 5 and "FD003" in entry["file"]


def test_main_exits_with_a_message_when_data_is_missing(project, small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with pytest.raises(SystemExit) as stop:
        make_samples.main(["--n", "1"])
    assert "train_FD001.txt" in str(stop.value) or "not found" in str(stop.value).lower()
    assert _sample_files(project) == []


def test_main_rejects_bad_arguments(project):
    for argv in (["--source", "bogus"], ["--subset", "FD009"], ["--n", "x"]):
        with pytest.raises(SystemExit) as stop:
            make_samples.main(argv)
        assert stop.value.code == 2


def test_main_with_n_zero_exits_with_a_message(project, data, small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with pytest.raises(SystemExit) as stop:
        make_samples.main(["--n", "0"])
    assert "n must be >= 1" in str(stop.value)


def test_sample_dir_follows_the_project_root(project):
    assert make_samples.sample_dir() == project / "app" / "sample_data"


def test_the_script_runs_from_another_folder(tmp_path):
    result = subprocess.run([sys.executable, str(Path(make_samples.__file__)), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0 and "--source" in result.stdout, result.stderr


# ---------------------------------------------------------------- cut points and edge cases
def test_each_cut_is_exactly_what_sample_cut_points_draws(project, data, small_cfg):
    from src import features
    train = data_loader.load_train("FD001")
    for entry in make_samples.make_synthetic_samples("FD001", small_cfg, n=20, seed=3):
        engine = train[train["unit_id"] == entry["unit_id"]]
        expected = features.sample_cut_points(engine, 1, small_cfg["cut_min_history"], 3).loc[0, "cycle"]
        assert entry["n_cycles"] == expected


def test_cuts_respect_the_minimum_history_and_stop_before_failure(project, data, small_cfg):
    cfg = dict(small_cfg, cut_min_history=40)  # every synthetic engine has 45 to 79 cycles
    train = data_loader.load_train("FD001")
    entries = make_samples.make_synthetic_samples("FD001", cfg, n=20)
    assert len(entries) == 20
    for entry in entries:
        length = int((train["unit_id"] == entry["unit_id"]).sum())
        assert 40 <= entry["n_cycles"] <= length - 1


def test_engines_are_picked_at_random_not_just_the_first_ones(project, data, small_cfg):
    picks = {tuple(sorted(e["unit_id"] for e in make_samples.make_synthetic_samples("FD001", small_cfg, n=3, seed=s)))
             for s in range(10)}
    assert len(picks) > 3 and picks != {(1, 2, 3)}


def test_a_one_cycle_engine_is_skipped(project, data, small_cfg, monkeypatch):
    train = data_loader.load_train("FD001")
    extra = train.iloc[[0]].copy()
    extra["unit_id"], extra["cycle"] = 999, 1
    monkeypatch.setattr(data_loader, "load_train", lambda subset: pd.concat([train, extra], ignore_index=True))
    entries = make_samples.make_synthetic_samples("FD001", small_cfg, n=21)
    assert len(entries) == 20 and 999 not in [e["unit_id"] for e in entries]


def test_main_exits_when_no_sample_could_be_made(project, data, small_cfg, monkeypatch):
    train = data_loader.load_train("FD001")
    one_cycle = train[train["cycle"] == 1].copy()  # every engine has a single cycle: no valid cut anywhere
    monkeypatch.setattr(data_loader, "load_train", lambda subset: one_cycle)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with pytest.raises(SystemExit) as stop:
        make_samples.main(["--n", "2"])
    assert "No synthetic samples could be made" in str(stop.value)
    assert not (project / "app" / "sample_data" / "samples_manifest.json").exists()
