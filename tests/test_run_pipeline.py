from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_data, run_pipeline
from src import config, error_analysis, evaluate, train, visualize

ORDER = ["check_data", "train", "evaluate", "error_analysis", "visualize"]


@pytest.fixture()
def calls(monkeypatch):
    """Replace every step by a recorder, so these tests check only the order and the stopping rules."""
    log = []
    monkeypatch.setattr(check_data, "main", lambda argv=None: log.append(("check_data", argv)) or 0)
    for name, module in (("train", train), ("evaluate", evaluate), ("error_analysis", error_analysis),
                         ("visualize", visualize)):
        monkeypatch.setattr(module, "main", lambda name=name: log.append((name, None)))
    return log


def _names(calls):
    return [name for name, _ in calls]


def test_steps_run_in_the_documented_order(calls):
    assert run_pipeline.main([]) == 0
    assert _names(calls) == ORDER
    assert run_pipeline.PIPELINE_STEPS == tuple(ORDER)


def test_check_data_is_called_without_arguments(calls):
    run_pipeline.main([])
    assert calls[0] == ("check_data", [])  # so it checks the subset set in config.yaml


@pytest.mark.parametrize("argv, expected", [
    (["--from", "evaluate"], ORDER[2:]),
    (["--to", "train"], ORDER[:2]),
    (["--from", "train", "--to", "evaluate"], ORDER[1:3]),
    (["--from", "visualize"], ["visualize"]),
    (["--from", "train", "--to", "train"], ["train"]),
])
def test_from_and_to_select_a_range(calls, argv, expected):
    assert run_pipeline.main(argv) == 0
    assert _names(calls) == expected


def test_a_failing_step_stops_the_pipeline_and_says_how_to_resume(calls, monkeypatch, caplog):
    def broken():
        calls.append(("train", None))
        raise SystemExit("No trained models were produced: boom")
    monkeypatch.setattr(train, "main", broken)
    with caplog.at_level(logging.INFO):
        assert run_pipeline.main([]) == 1
    assert _names(calls) == ["check_data", "train"]  # evaluate, error_analysis, visualize never ran
    assert "Step 'train' failed: No trained models were produced: boom" in caplog.text
    assert "--from train" in caplog.text
    assert "FAILED" in caplog.text


def test_check_data_reporting_missing_files_stops_before_training(calls, monkeypatch):
    monkeypatch.setattr(check_data, "main", lambda argv=None: calls.append(("check_data", argv)) or 1)
    assert run_pipeline.main([]) == 1
    assert _names(calls) == ["check_data"]


@pytest.mark.parametrize("code, ok", [(None, True), (0, True), (3, False), ("message", False)])
def test_system_exit_codes(calls, monkeypatch, code, ok):
    def leaves():
        calls.append(("evaluate", None))
        raise SystemExit(code)
    monkeypatch.setattr(evaluate, "main", leaves)
    assert run_pipeline.main(["--from", "evaluate"]) == (0 if ok else 1)
    assert (_names(calls) == ["evaluate", "error_analysis", "visualize"]) == ok


def test_a_numeric_exit_code_is_explained(calls, monkeypatch, caplog):
    monkeypatch.setattr(visualize, "main", lambda: (_ for _ in ()).throw(SystemExit(7)))
    with caplog.at_level(logging.INFO):
        assert run_pipeline.main(["--from", "visualize"]) == 1
    assert "exit code 7" in caplog.text


def test_an_unexpected_error_is_not_hidden(calls, monkeypatch):
    def crash():
        raise RuntimeError("a real bug")
    monkeypatch.setattr(error_analysis, "main", crash)
    with pytest.raises(RuntimeError, match="a real bug"):
        run_pipeline.main([])
    assert _names(calls) == ["check_data", "train", "evaluate"]


def test_bad_arguments_exit_with_code_2(calls):
    for argv in (["--from", "bogus"], ["--to", "nothing"], ["--from", "visualize", "--to", "train"]):
        with pytest.raises(SystemExit) as stop:
            run_pipeline.main(argv)
        assert stop.value.code == 2
    assert calls == []


def test_run_pipeline_rejects_unknown_or_reversed_steps(calls):
    with pytest.raises(ValueError, match="unknown step"):
        run_pipeline.run_pipeline("bogus")
    with pytest.raises(ValueError, match="comes after"):
        run_pipeline.run_pipeline("evaluate", "train")


def test_summary_lists_every_step_that_ran(calls, caplog):
    with caplog.at_level(logging.INFO):
        run_pipeline.main(["--to", "evaluate"])
    summary = [r.getMessage() for r in caplog.records if "Pipeline summary" in r.getMessage()][0]
    for name in ORDER[:3]:
        assert name in summary and "ok" in summary
    assert "error_analysis" not in summary and "visualize" not in summary


def test_test_set_reminder_only_when_evaluate_ran(calls, caplog):
    with caplog.at_level(logging.INFO):
        run_pipeline.main(["--to", "train"])
    assert "Changes made after viewing test results" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO):
        run_pipeline.main(["--from", "evaluate"])
    assert "Changes made after viewing test results" in caplog.text and "REPORTED, not used to choose" in caplog.text


def test_the_final_message_points_to_the_app_and_make_samples(calls, caplog):
    with caplog.at_level(logging.INFO):
        run_pipeline.main([])
    assert "streamlit run app/streamlit_app.py" in caplog.text and "make_samples.py" in caplog.text


def test_make_samples_is_not_a_pipeline_step():
    assert "make_samples" not in run_pipeline.PIPELINE_STEPS


def test_source_text_never_mentions_the_test_loaders():
    assert "load_test" not in Path(run_pipeline.__file__).read_text(encoding="utf-8")


def test_the_script_runs_from_another_folder(tmp_path):
    result = subprocess.run([sys.executable, str(Path(run_pipeline.__file__)), "--help"], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0 and "--from" in result.stdout, result.stderr


# ---------------------------------------------------------------- the real steps, on synthetic data
def test_end_to_end_on_synthetic_data(make_raw_files, small_cfg, monkeypatch, caplog):
    make_raw_files("FD001", n_train=24, n_test=8)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with caplog.at_level(logging.INFO):
        assert run_pipeline.main([]) == 0
    subset = "FD001"
    assert sorted(p.stem for p in (config.MODELS_DIR / subset).glob("*.joblib")) == sorted(
        ["ridge", "random_forest", "xgboost", "dummy_mean"])
    assert (config.METRICS_DIR / f"model_comparison_{subset}.csv").exists()
    assert list(config.METRICS_DIR.glob(f"error_analysis_{subset}_ridge_test.csv"))
    assert (config.FIG_DIR / f"model_comparison_{subset}.png").exists()
    assert "ok" in caplog.text and "FAILED" not in caplog.text


def test_end_to_end_without_data_stops_at_check_data(small_cfg, monkeypatch, caplog):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with caplog.at_level(logging.INFO):
        assert run_pipeline.main([]) == 1
    assert not list(config.MODELS_DIR.glob("*/*.joblib"))
    assert "Step 'check_data' failed" in caplog.text


def test_resuming_after_a_fix(make_raw_files, small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    assert run_pipeline.main(["--from", "train", "--to", "train"]) == 1  # no data yet: train stops with a message
    make_raw_files("FD001", n_train=24, n_test=8)
    assert run_pipeline.main(["--from", "train"]) == 0
