"""Unit tests for scripts/evaluate_v2.py."""
from __future__ import annotations

from scripts import evaluate_v2


def test_log_test_view_appends_correctly(tmp_path, monkeypatch) -> None:
    fake_reports = tmp_path / "reports"
    fake_reports.mkdir(parents=True, exist_ok=True)
    fake_log = fake_reports / "test_view_log.md"
    fake_log.write_text("# Existing Log\n", encoding="utf-8")

    from src import config
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)

    evaluate_v2.log_test_view("FD001", "python scripts/evaluate_v2.py --subset FD001")
    content = fake_log.read_text(encoding="utf-8")

    assert "Model Improvement v2 Evaluation: FD001" in content
    assert "config_v2.yaml" in content
    assert "Exploratory evaluation" in content
