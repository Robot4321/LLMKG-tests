from __future__ import annotations

from pathlib import Path

from llmkg.config import Config
from llmkg.eval_runner import run_eval


def test_run_eval_bundle():
    root = Path(__file__).parent / "eval"
    report = run_eval(
        Config(),
        root / "test_queries.json",
        root / "test_memories.json",
    )
    assert report["total_queries"] >= 5
    assert report["avg_recall_at_5"] >= 0.8
    assert report["avg_precision_at_5"] > 0.0
    assert report["failures"] == []
