from __future__ import annotations

from unittest.mock import MagicMock, patch

from llmkg.config import Config
from llmkg.reranker import Reranker
from llmkg.searchers import SearchHit


def _make_hit(
    memory_id: str,
    md_path: str = "/tmp/test.md",
    title: str = "test",
) -> SearchHit:
    return SearchHit(memory_id=memory_id, score=0.5, md_path=md_path, title=title)


class TestReranker:
    def test_empty_candidates_returns_empty(self):
        cfg = Config()
        reranker = Reranker(cfg)
        assert reranker.rerank("some query", []) == []

    def test_scores_are_continuous_floats(self):
        cfg = Config()
        reranker = Reranker(cfg)

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.97, 0.03, 0.61]
        Reranker._model = mock_model

        candidates = [_make_hit("a"), _make_hit("b"), _make_hit("c")]

        with patch.object(Reranker, "_read_content", return_value="some doc text"):
            results = reranker.rerank("test query", candidates, top_k=3)

        scores = [result.score for result in results]
        assert len(set(scores)) == len(scores)
        assert all(0.0 <= score <= 1.0 for score in scores)
        assert scores == sorted(scores, reverse=True)

        Reranker._model = None

    def test_confidence_threshold_filters_low_scores(self):
        cfg = Config()
        cfg.reranker.confidence_threshold = 0.5
        reranker = Reranker(cfg)

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.97, 0.03, 0.61]
        Reranker._model = mock_model

        candidates = [_make_hit("a"), _make_hit("b"), _make_hit("c")]

        with patch.object(Reranker, "_read_content", return_value="some doc text"):
            results = reranker.rerank("test query", candidates, top_k=5)

        assert len(results) == 2
        assert all(result.score >= 0.5 for result in results)

        Reranker._model = None

    def test_graceful_degradation_on_model_failure(self):
        cfg = Config()
        reranker = Reranker(cfg)

        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("model crashed")
        Reranker._model = mock_model

        candidates = [_make_hit("a"), _make_hit("b")]

        with patch.object(Reranker, "_read_content", return_value="text"):
            results = reranker.rerank("query", candidates, top_k=2)

        assert len(results) == 2
        assert results[0].memory_id == "a"

        Reranker._model = None

    def test_batch_predict_called_once(self):
        cfg = Config()
        reranker = Reranker(cfg)

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.8, 0.7, 0.6, 0.5]
        Reranker._model = mock_model

        candidates = [_make_hit(f"mem_{idx}") for idx in range(5)]

        with patch.object(Reranker, "_read_content", return_value="text"):
            reranker.rerank("query", candidates, top_k=3)

        assert mock_model.predict.call_count == 1
        pairs = mock_model.predict.call_args[0][0]
        assert len(pairs) == 5

        Reranker._model = None

    def test_model_loads_only_once(self):
        Reranker._model = None
        cfg = Config()

        with patch("sentence_transformers.CrossEncoder") as mock_cross_encoder:
            mock_instance = MagicMock()
            mock_cross_encoder.return_value = mock_instance

            Reranker._get_model(cfg.reranker.model_id)
            assert mock_cross_encoder.call_count == 1

            Reranker._get_model(cfg.reranker.model_id)
            assert mock_cross_encoder.call_count == 1

        Reranker._model = None
