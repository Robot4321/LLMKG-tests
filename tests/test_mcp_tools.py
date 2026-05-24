from __future__ import annotations

from unittest.mock import MagicMock, patch

from llmkg.config import Config, PathsConfig
from llmkg.mcp_server import (
    memory_search,
    memory_status,
    memory_store,
    memory_update,
)
from llmkg.searcher import MemoryResult


def _cfg(tmp_path):
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.ensure_dirs()
    return cfg


def test_memory_store_returns_confirmation(tmp_path):
    fake_cfg = _cfg(tmp_path)
    fake_result = MagicMock(
        skipped=False,
        memory_id="mem_001",
        title="JWT auth decision",
        md_path="/tmp/mem_001.md",
    )
    indexer = MagicMock()
    indexer.index.return_value = fake_result
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.mcp_server.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.indexer.MemoryIndexer", return_value=indexer),
    ):
        response = memory_store("test text", tags="a,b")
    assert "Stored memory" in response
    assert "mem_001" in response


def test_memory_search_returns_formatted_results(tmp_path):
    fake_cfg = _cfg(tmp_path)
    fake_cfg.retrieval.max_inject_chars = 3000
    results = [
        MemoryResult(
            memory_id="mem_001",
            title="Auth decision",
            md_path="/tmp/mem_001.md",
            content="## Decision\nUse JWT.",
            rrf_score=0.9,
            categories=["decision"],
            tags=["auth"],
            created_at="2026-05-01T00:00:00+00:00",
        )
    ]
    formatter = MagicMock()
    formatter.format_for_context.return_value = "formatted memory"
    searcher = MagicMock()
    searcher.search.return_value = results
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.mcp_server.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.searcher.MemorySearcher", return_value=searcher),
        patch("llmkg.searcher.OutputFormatter", return_value=formatter),
        patch("llmkg.graph.MemoryGraph", return_value=MagicMock(available=True)),
    ):
        response = memory_search("auth")
    assert response == "formatted memory"


def test_memory_store_redacts_secrets(tmp_path):
    fake_cfg = _cfg(tmp_path)
    fake_result = MagicMock(skipped=True, skip_reason="duplicate")
    indexer = MagicMock()
    indexer.index.return_value = fake_result
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.mcp_server.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.privacy.SecretFilter.redact", return_value="[REDACTED]") as redact,
        patch("llmkg.indexer.MemoryIndexer", return_value=indexer),
    ):
        memory_store("sk-secret-value-abcdefghijklmnopqrstuvwxyz")
    redact.assert_called_once()


def test_memory_search_empty_returns_message(tmp_path):
    fake_cfg = _cfg(tmp_path)
    fake_cfg.retrieval.max_inject_chars = 3000
    searcher = MagicMock()
    searcher.search.return_value = []
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.mcp_server.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.searcher.MemorySearcher", return_value=searcher),
        patch("llmkg.graph.MemoryGraph", return_value=MagicMock(available=True)),
    ):
        response = memory_search("nothing")
    assert response == "No relevant memories found."


def test_memory_update_returns_summary(tmp_path):
    fake_cfg = _cfg(tmp_path)
    fake_result = MagicMock(mode="append", memory_id="mem_001", new_memory_id="")
    updater = MagicMock()
    updater.update.return_value = fake_result
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.mcp_server.HealthChecker.ensure_embedding_available", return_value=True),
        patch("llmkg.updater.MemoryUpdater", return_value=updater),
    ):
        response = memory_update("mem_001", "append", "new text")
    assert "Updated (append): mem_001" == response


def test_memory_status_returns_plain_text(tmp_path):
    fake_cfg = _cfg(tmp_path)
    indexer = MagicMock()
    indexer.health_check.return_value = {"lm_studio": True, "database": True}
    with (
        patch("llmkg.mcp_server._cfg", return_value=fake_cfg),
        patch("llmkg.indexer.MemoryIndexer", return_value=indexer),
        patch("llmkg.mcp_server.HealthChecker.ensure_generative_available", return_value=False),
        patch("llmkg.graph.MemoryGraph", return_value=MagicMock(available=True)),
    ):
        response = memory_status()
    assert response.startswith("llmkg status:")
