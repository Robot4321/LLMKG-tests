from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from llmkg.config import Config, PathsConfig
from llmkg.contradiction import ContradictionDetector
from llmkg.searcher import MemoryResult


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path / "vault", db=tmp_path / "index.db")
    cfg.ensure_dirs()
    return cfg


def _result(memory_id: str, content: str, score: float = 0.9) -> MemoryResult:
    return MemoryResult(
        memory_id=memory_id,
        title=memory_id,
        md_path=f"/tmp/{memory_id}.md",
        content=content,
        rrf_score=score,
        categories=["decision"],
        tags=["auth"],
        created_at="2026-05-01T00:00:00+00:00",
    )


def test_detects_direct_contradiction(cfg: Config):
    detector = ContradictionDetector(cfg)
    with (
        patch.object(detector._searcher, "search", return_value=[_result("mem_old", "Use JWT")]),
        patch.object(detector, "_check_contradiction", return_value=True),
    ):
        contradicted = detector.find_contradicted("Switched to session cookies")
    assert contradicted == ["mem_old"]


def test_no_false_positive_on_related(cfg: Config):
    detector = ContradictionDetector(cfg)
    with (
        patch.object(detector._searcher, "search", return_value=[_result("mem_old", "Use JWT")]),
        patch.object(detector, "_check_contradiction", return_value=False),
    ):
        contradicted = detector.find_contradicted("Added rate limiting")
    assert contradicted == []


def test_graceful_failure_no_llm(cfg: Config):
    detector = ContradictionDetector(cfg)
    with (
        patch.object(detector._searcher, "search", return_value=[_result("mem_old", "Use JWT")]),
        patch.object(detector, "_check_contradiction", side_effect=ConnectionError("down")),
    ):
        contradicted = detector.find_contradicted("Switched to session cookies")
    assert contradicted == []
