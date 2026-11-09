from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_data
from src import config, data_loader


def test_expected_files_names_and_dir():
    files = check_data.expected_files("FD003")
    assert [f.name for f in files] == ["train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"]
    assert all(f.parent == config.RAW_DIR for f in files)


def test_expected_files_bad_subset():
    with pytest.raises(ValueError):
        check_data.expected_files("FD009")


def test_names_match_what_data_loader_reads(make_raw_files):
    make_raw_files("FD001")
    assert all(f.is_file() for f in check_data.expected_files("FD001"))
    data_loader.load_train("FD001")


def test_all_present_exit_0(make_raw_files, capsys, small_cfg, monkeypatch):
    make_raw_files("FD001")
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    assert check_data.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("ok ") == 3 and "MISSING" not in out and "download" not in out.lower().replace("downloaded", "")
    assert "All files found" in out


def test_one_missing(make_raw_files, capsys):
    make_raw_files("FD001")
    (config.RAW_DIR / "RUL_FD001.txt").unlink()
    assert check_data.main(["--subset", "FD001"]) == 1
    out = capsys.readouterr().out
    lines = {l.split()[1]: l.split()[0] for l in out.splitlines() if l.startswith("  ") and l.strip().split()[0] in ("ok", "MISSING")}
    assert lines == {"train_FD001.txt": "ok", "test_FD001.txt": "ok", "RUL_FD001.txt": "MISSING"}
    assert f"Checking FD001 in {config.RAW_DIR}\n" in out
    assert f"Copy those files directly into {config.RAW_DIR} " in out and "Search the web" in out


def test_all_missing_mentions_all_three(capsys):
    assert check_data.main(["--subset", "FD004"]) == 1
    out = capsys.readouterr().out
    assert out.count("MISSING") == 3
    assert "train_FD004.txt, test_FD004.txt, RUL_FD004.txt" in out


def test_empty_file_and_folder(make_raw_files):
    make_raw_files("FD001")
    (config.RAW_DIR / "train_FD001.txt").write_text("")
    (config.RAW_DIR / "test_FD001.txt").unlink()
    (config.RAW_DIR / "test_FD001.txt").mkdir()
    problems = check_data.find_problems("FD001")
    assert {p.name: r.split()[0] for p, r in problems.items()} == {"train_FD001.txt": "EMPTY", "test_FD001.txt": "NOT"}


def test_all_flag(make_raw_files, capsys):
    make_raw_files("FD001")
    assert check_data.main(["--all"]) == 1
    out = capsys.readouterr().out
    for s in config.VALID_SUBSETS:
        assert f"Checking {s}" in out
    assert out.count("MISSING") == 9
    for s in ("FD002", "FD003", "FD004"):
        make_raw_files(s)
    capsys.readouterr()
    assert check_data.main(["--all"]) == 0


def test_default_subset_comes_from_config(small_cfg, monkeypatch, capsys):
    cfg = dict(small_cfg, subset="FD002")
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)
    check_data.main([])
    out = capsys.readouterr().out
    assert out.count("Checking ") == 1 and "Checking FD002" in out


def test_config_error_exit_2(monkeypatch, capsys):
    def boom(*a, **k):
        raise ValueError("bad subset")
    monkeypatch.setattr(config, "load_config", boom)
    assert check_data.main([]) == 2
    assert "bad subset" in capsys.readouterr().out


def test_bad_args():
    with pytest.raises(SystemExit) as e:
        check_data.main(["--subset", "FD009"])
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        check_data.main(["--all", "--subset", "FD001"])


def test_never_opens_a_file(make_raw_files, monkeypatch, capsys):
    make_raw_files("FD001")
    def no(*a, **k):
        raise AssertionError("a file was opened")
    monkeypatch.setattr(builtins, "open", no)
    monkeypatch.setattr(Path, "open", no)
    monkeypatch.setattr(Path, "read_text", no)
    monkeypatch.setattr(Path, "read_bytes", no)
    assert check_data.main(["--subset", "FD001"]) == 0


def test_source_text():
    text = Path(check_data.__file__).read_text(encoding="utf-8")
    assert "load_test" not in text and "read_csv" not in text and "http" not in text


def test_runs_as_a_script_from_another_folder(tmp_path):
    result = subprocess.run([sys.executable, str(Path(check_data.__file__)), "--subset", "FD001"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert "Checking FD001" in result.stdout, result.stderr
    assert result.returncode in (0, 1)
