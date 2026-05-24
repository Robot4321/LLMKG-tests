from __future__ import annotations

from llmkg.config import Config
from llmkg.searcher import MemorySearcher, RRFMerger
from llmkg.searchers import SearchHit


def test_min_rrf_score_is_respected():
    cfg = Config()
    cfg.retrieval.min_rrf_score = 0.05
    cfg.retrieval.rrf_k = 60
    cfg.retrieval.top_k_final = 5

    searcher = MemorySearcher(cfg)
    assert searcher._merger._min_score == 0.05


def test_rrf_merger_filters_below_min_score():
    merger = RRFMerger(k=60, min_score=0.05)

    high_hit = SearchHit(
        memory_id="high",
        score=0.9,
        md_path="/tmp/t.md",
        title="high",
    )
    low_hit = SearchHit(
        memory_id="low",
        score=0.001,
        md_path="/tmp/t.md",
        title="low",
    )

    results = merger.merge([high_hit], [low_hit])
    assert all(result.score >= 0.05 for result in results)
