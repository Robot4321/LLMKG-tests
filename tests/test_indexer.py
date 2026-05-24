from __future__ import annotations
"""Tests for llmkg.indexer — index pipeline with mocked embedder."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llmkg.config import Config, PathsConfig


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Config with vault in a temp directory."""
    c = Config()
    c.paths = PathsConfig(vault=tmp_path, db=tmp_path / "test.db")
    c.embedding.dim = 4
    c.embedding.version = "mock-embed-v1"
    c.ensure_dirs()
    return c


FAKE_EMBEDDING = [0.1, 0.2, 0.3, 0.4]


def _patch_embedder(cfg):
    """Context manager: patch EmbeddingClient so no HTTP call is made."""
    mock = MagicMock()
    mock.embed.return_value = FAKE_EMBEDDING
    mock.embed_batch.return_value = [FAKE_EMBEDDING]
    return patch("llmkg.indexer.EmbeddingClient", return_value=mock)


def test_index_success(cfg):
    """index() stores a memory and returns an IndexResult with memory_id."""
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        result = indexer.index(text="Architecture decision: chose PostgreSQL for multi-user writes.")

    assert result.skipped is False
    assert result.memory_id.startswith("mem_")
    assert len(result.title) > 0

    md_path = Path(result.md_path)
    assert md_path.exists()


def test_index_creates_markdown_file(cfg):
    """.md file is written to the memories directory."""
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        result = indexer.index(text="Pattern for exponential backoff in retry logic.")

    assert Path(result.md_path).parent == cfg.paths.memories_dir


def test_index_duplicate_returns_skipped(cfg):
    """Indexing identical content twice returns skipped=True on second call."""
    from llmkg.indexer import MemoryIndexer

    text = "Unique content that should only be indexed once."

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        result1 = indexer.index(text=text)
        result2 = indexer.index(text=text)

    assert result1.skipped is False
    assert result2.skipped is True
    assert result2.skip_reason != ""


def test_index_validation_error_empty_text(cfg):
    """Empty text raises ValidationError."""
    from llmkg.exceptions import ValidationError
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        with pytest.raises(ValidationError):
            indexer.index(text="")


def test_index_validation_error_too_long(cfg):
    """Excessively long text raises ValidationError."""
    from llmkg.exceptions import ValidationError
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        # exceed max_content_chars (default 32000)
        with pytest.raises(ValidationError):
            indexer.index(text="x" * 100_000)


def test_index_embedding_error_rollback(cfg, tmp_path):
    """If EmbeddingClient.embed() raises, no .md file is left behind."""
    from llmkg.embedder import EmbeddingClient
    from llmkg.exceptions import EmbeddingError
    from llmkg.indexer import MemoryIndexer

    failing_mock = MagicMock()
    failing_mock.embed.side_effect = EmbeddingError("LM Studio offline")

    with patch("llmkg.indexer.EmbeddingClient", return_value=failing_mock):
        indexer = MemoryIndexer(cfg)
        with pytest.raises(EmbeddingError):
            indexer.index(text="Something that will fail to embed.")

    # no orphan .md files
    md_files = list(cfg.paths.memories_dir.glob("*.md"))
    assert len(md_files) == 0


def test_index_extra_frontmatter(cfg):
    """extra_frontmatter dict is written into the .md YAML."""
    import frontmatter
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        result = indexer.index(
            text="Superseding previous architecture decision.",
            extra_frontmatter={"supersedes": "[[mem_old_001]]"},
        )

    post = frontmatter.load(Path(result.md_path))
    assert post.metadata.get("supersedes") == "[[mem_old_001]]"


def test_index_custom_tags_and_title(cfg):
    """Explicit tags and title are stored in the .md frontmatter."""
    import frontmatter
    from llmkg.indexer import MemoryIndexer

    with _patch_embedder(cfg):
        indexer = MemoryIndexer(cfg)
        result = indexer.index(
            text="Learning about sqlite-vec extension loading.",
            tags=["sqlite", "vector-db"],
            title="sqlite-vec setup",
        )

    post = frontmatter.load(Path(result.md_path))
    assert post.metadata.get("title") == "sqlite-vec setup"
