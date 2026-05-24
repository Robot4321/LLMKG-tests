from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llmkg.config import Config, PathsConfig
from llmkg.searcher import MemorySearcher
from llmkg.searchers import GraphSearcher, KeywordSearcher, VectorSearcher


class FakeEmbedder:
    def __init__(self, cfg):
        pass

    def embed(self, text):
        return [0.1, 0.2, 0.3, 0.4]


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.embedding.dim = 4
    cfg.ensure_dirs()
    return cfg


def test_single_connection_used(cfg: Config):
    with (
        patch("llmkg.searcher.sqlite3.connect") as mock_connect,
        patch("llmkg.searcher.sqlite_vec.load"),
        patch("llmkg.searcher.EmbeddingClient", FakeEmbedder),
    ):
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        searcher = MemorySearcher(cfg)
        searcher._vec_searcher.search = lambda *args, **kwargs: []
        searcher._kw_searcher.search = lambda *args, **kwargs: []
        searcher._rg_searcher.search = lambda *args, **kwargs: []
        searcher._graph_searcher.search = lambda *args, **kwargs: []
        searcher.search("query", use_reranker=False)

        assert mock_connect.call_count == 1


def test_connection_closed_on_success(cfg: Config):
    with (
        patch("llmkg.searcher.sqlite3.connect") as mock_connect,
        patch("llmkg.searcher.sqlite_vec.load"),
        patch("llmkg.searcher.EmbeddingClient", FakeEmbedder),
    ):
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        searcher = MemorySearcher(cfg)
        searcher._vec_searcher.search = lambda *args, **kwargs: []
        searcher._kw_searcher.search = lambda *args, **kwargs: []
        searcher._rg_searcher.search = lambda *args, **kwargs: []
        searcher._graph_searcher.search = lambda *args, **kwargs: []
        searcher.search("query", use_reranker=False)

        mock_conn.close.assert_called_once()


def test_connection_closed_on_error(cfg: Config):
    with (
        patch("llmkg.searcher.sqlite3.connect") as mock_connect,
        patch("llmkg.searcher.sqlite_vec.load"),
        patch("llmkg.searcher.EmbeddingClient", FakeEmbedder),
    ):
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        searcher = MemorySearcher(cfg)
        searcher._vec_searcher.search = MagicMock(side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError):
            searcher.search("query", use_reranker=False)

        mock_conn.close.assert_called_once()


def test_backward_compat_no_conn(cfg: Config):
    with (
        patch("llmkg.searchers.sqlite3.connect") as mock_connect,
        patch("llmkg.searchers.sqlite_vec.load"),
    ):
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchall.return_value = []
        mock_connect.return_value = mock_conn

        vector = VectorSearcher(cfg, FakeEmbedder(cfg))
        keyword = KeywordSearcher(cfg)
        graph = GraphSearcher(cfg, MagicMock(available=False))

        assert vector.search("query") == []
        assert keyword.search("query") == []
        assert graph.search("query") == []
        assert mock_connect.call_count >= 2
