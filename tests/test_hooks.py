from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from llmkg.cli import app
from llmkg.config import Config, PathsConfig
from llmkg.searcher import MemoryResult

runner = CliRunner()


def _cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.ensure_dirs()
    return cfg


def test_session_start_emits_context(tmp_path: Path):
    cfg = _cfg(tmp_path)
    results = [
        MemoryResult(
            memory_id="mem_1",
            title="Auth decision",
            md_path="/tmp/mem_1.md",
            content="## Decision\nUse JWT",
            rrf_score=0.9,
            categories=["decision"],
            tags=["auth"],
            created_at="2026-05-01T00:00:00+00:00",
        )
    ]
    payload = {"session_id": "s1", "cwd": "/tmp/project", "transcript_path": "/tmp/t.jsonl"}
    formatter = MagicMock()
    formatter.format_for_context.return_value = "context block"
    with (
        patch("llmkg.cli._load_cfg", return_value=cfg),
        patch("llmkg.health.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.searcher.MemorySearcher.search", return_value=results),
        patch("llmkg.searcher.OutputFormatter", return_value=formatter),
    ):
        result = runner.invoke(app, ["hook", "session-start"], input=json.dumps(payload))
    assert result.exit_code == 0
    assert "Relevant memories" in result.stdout


def test_stop_appends_buffer(tmp_path: Path):
    cfg = _cfg(tmp_path)
    payload = {
        "session_id": "s1",
        "cwd": "/tmp/project",
        "transcript_path": "/tmp/t.jsonl",
        "last_assistant_message": "Important fix applied.",
    }
    with patch("llmkg.cli._load_cfg", return_value=cfg):
        result = runner.invoke(app, ["hook", "stop"], input=json.dumps(payload))
    assert result.exit_code == 0
    buffer_path = cfg.paths.sessions_dir / "s1.hook_buffer.jsonl"
    assert buffer_path.exists()
    assert "Important fix applied." in buffer_path.read_text(encoding="utf-8")


def test_pre_compact_reads_transcript_and_clears_buffer(tmp_path: Path):
    cfg = _cfg(tmp_path)
    transcript_path = tmp_path / "transcript.jsonl"
    transcript_path.write_text("session transcript", encoding="utf-8")
    buffer_path = cfg.paths.sessions_dir / "s1.hook_buffer.jsonl"
    buffer_path.write_text(json.dumps({"last_assistant_message": "buffered"}) + "\n", encoding="utf-8")
    payload = {
        "session_id": "s1",
        "cwd": "/tmp/project",
        "transcript_path": str(transcript_path),
        "trigger": "auto",
    }
    with (
        patch("llmkg.cli._load_cfg", return_value=cfg),
        patch("llmkg.health.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.health.HealthChecker.ensure_generative_available", return_value=True),
        patch("llmkg.consolidator.Consolidator.consolidate", return_value=[]),
    ):
        result = runner.invoke(app, ["hook", "pre-compact"], input=json.dumps(payload))
    assert result.exit_code == 0
    assert not buffer_path.exists()


def test_session_end_stores_summary(tmp_path: Path):
    cfg = _cfg(tmp_path)
    transcript_path = tmp_path / "transcript.jsonl"
    transcript_path.write_text("session transcript", encoding="utf-8")
    payload = {
        "session_id": "s1",
        "cwd": "/tmp/project",
        "transcript_path": str(transcript_path),
        "reason": "other",
    }
    with (
        patch("llmkg.cli._load_cfg", return_value=cfg),
        patch("llmkg.health.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.health.HealthChecker.ensure_generative_available", return_value=True),
        patch("llmkg.consolidator.Consolidator.consolidate", return_value=[]),
        patch("llmkg.consolidator.Consolidator.summarize_session", return_value="Finished auth work."),
        patch("llmkg.indexer.MemoryIndexer.index") as index_mock,
    ):
        result = runner.invoke(app, ["hook", "session-end"], input=json.dumps(payload))
    assert result.exit_code == 0
    index_mock.assert_called_once()


def test_install_hooks_merges_settings(tmp_path: Path):
    settings_root = tmp_path / ".claude"
    settings_root.mkdir(parents=True)
    settings_path = settings_root / "settings.json"
    settings_path.write_text(json.dumps({"hooks": {}, "mcpServers": {}}), encoding="utf-8")

    with (
        patch("llmkg.cli.Path.home", return_value=tmp_path),
    ):
        result = runner.invoke(app, ["install-hooks"])
    assert result.exit_code == 0
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "SessionStart" in saved["hooks"]
    assert "llmkg" in saved["mcpServers"]
