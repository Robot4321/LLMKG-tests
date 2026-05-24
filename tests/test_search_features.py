from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
import sqlite3

from llmkg.config import Config, PathsConfig
from llmkg.indexer import MemoryIndexer
from llmkg.searcher import MemorySearcher
from llmkg.searchers import SearchHit

pytest.importorskip("kuzu")

FAKE_EMBED = [0.1, 0.2, 0.3, 0.4]


class FakeEmbedder:
    def __init__(self, cfg):
        pass

    def embed(self, text):
        return FAKE_EMBED

    def embed_batch(self, texts):
        return [FAKE_EMBED for _ in texts]

    def health_check(self):
        return True


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.embedding.dim = 4
    cfg.embedding.version = "test-search-v1"
    cfg.ensure_dirs()
    return cfg


def test_graph_search_finds_connected_memory(cfg: Config):
    cfg.retrieval.min_rrf_score = 0.015
    with patch("llmkg.indexer.EmbeddingClient", FakeEmbedder):
        indexer = MemoryIndexer(cfg)
        sensor = indexer.index(
            text="## Learning\nEC sensor drift increases after 3 months.",
            tags=["EC", "calibration", "sensor"],
            session_id="hydro",
        )
        related = indexer.index(
            text="## Solution\nRecalibrate monthly to prevent drift.",
            tags=["EC", "calibration", "maintenance"],
            session_id="hydro",
        )

    with patch("llmkg.searcher.EmbeddingClient", FakeEmbedder):
        searcher = MemorySearcher(cfg)
        searcher._vec_searcher.search = lambda *args, **kwargs: []
        searcher._kw_searcher.search = lambda *args, **kwargs: []
        searcher._rg_searcher.search = lambda *args, **kwargs: []
        results = searcher.search("sensor", use_reranker=False)

    ids = [result.memory_id for result in results]
    assert sensor.memory_id in ids
    assert related.memory_id in ids


def test_time_decay_prefers_recent_hit(cfg: Config):
    cfg.retrieval.time_decay = True
    cfg.retrieval.time_decay_halflife_days = 90
    searcher = MemorySearcher(cfg)

    now = datetime.now(timezone.utc)
    old_date = (now - timedelta(days=180)).date().isoformat()
    new_date = now.date().isoformat()

    hits = [
        SearchHit(memory_id="old", score=1.0, md_path="old.md", title="old", created_at=old_date),
        SearchHit(memory_id="new", score=1.0, md_path="new.md", title="new", created_at=new_date),
    ]
    decayed = searcher._apply_time_decay(hits)
    assert decayed[0].memory_id == "new"


def test_importance_weighting_prefers_higher_importance(cfg: Config):
    with patch("llmkg.indexer.EmbeddingClient", FakeEmbedder):
        indexer = MemoryIndexer(cfg)
        low = indexer.index(text="## Decision\nLow.", importance=1)
        high = indexer.index(text="## Decision\nHigh.", importance=5)

    searcher = MemorySearcher(cfg)
    hits = [
        SearchHit(memory_id=low.memory_id, score=1.0, md_path=low.md_path, title="low"),
        SearchHit(memory_id=high.memory_id, score=1.0, md_path=high.md_path, title="high"),
    ]
    conn = sqlite3.connect(cfg.paths.db_file)
    try:
        weighted = searcher._apply_importance(hits, conn)
    finally:
        conn.close()
    assert weighted[0].memory_id == high.memory_id
