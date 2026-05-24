from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llmkg.config import Config, PathsConfig
from llmkg.consolidator import Consolidator
from llmkg.indexer import IndexResult


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.ensure_dirs()
    return cfg


def test_parse_json_memories_array():
    raw = '[{"title":"t","content":"## Decision\\nX","categories":["decision"],"tags":["x"],"importance":4}]'
    parsed = Consolidator._parse_json_memories(raw)
    assert len(parsed) == 1


def test_parse_json_memories_fenced():
    raw = "```json\n[{\"title\":\"t\",\"content\":\"## Decision\\nX\",\"categories\":[\"decision\"],\"tags\":[],\"importance\":3}]\n```"
    parsed = Consolidator._parse_json_memories(raw)
    assert len(parsed) == 1


def test_extract_memories_malformed_returns_empty(cfg: Config):
    consolidator = Consolidator(cfg)
    with patch.object(consolidator, "_run_text_prompt", return_value="{bad json"):
        assert consolidator._extract_memories("transcript") == []


def test_extract_memories_mixed_valid_invalid(cfg: Config):
    consolidator = Consolidator(cfg)
    raw = """
    [
      {"title":"good","content":"## Learning\\nUseful","categories":["learning"],"tags":["x"],"importance":3},
      {"title":"bad","categories":["learning"],"tags":[]}
    ]
    """
    with patch.object(consolidator, "_run_text_prompt", return_value=raw):
        extracted = consolidator._extract_memories("transcript")
    assert len(extracted) == 1
    assert extracted[0]["title"] == "good"


def test_consolidate_stores_valid_memories(cfg: Config):
    fake_indexer = MagicMock()
    fake_indexer.index.return_value = IndexResult(
        memory_id="mem_001",
        md_path="/tmp/mem_001.md",
        vec_rowid=1,
        title="Stored",
    )
    with patch("llmkg.consolidator.MemoryIndexer", return_value=fake_indexer):
        consolidator = Consolidator(cfg)
        with patch.object(
            consolidator,
            "_extract_memories",
            return_value=[
                {
                    "title": "Stored",
                    "content": "## Decision\nUse X",
                    "categories": ["decision"],
                    "tags": ["x"],
                    "importance": 4,
                }
            ],
        ):
            results = consolidator.consolidate("transcript", session_id="s1")
    assert len(results) == 1


def test_run_claude_cli_backend(cfg: Config):
    cfg.consolidation.use_claude_cli = True
    completed = MagicMock(stdout='[]')
    with patch("subprocess.run", return_value=completed) as run_mock:
        consolidator = Consolidator(cfg)
        result = consolidator._run_text_prompt("prompt")
    assert result == "[]"
    run_mock.assert_called_once()
