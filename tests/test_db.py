from __future__ import annotations
"""Tests for llmkg.db — schema creation, CRUD, deduplication."""
from pathlib import Path

import pytest

from llmkg.config import Config, PathsConfig


@pytest.fixture
def db_config(tmp_path: Path) -> Config:
    """Config pointing at a temp directory."""
    cfg = Config()
    cfg.paths = PathsConfig(vault=tmp_path, db=tmp_path / "test.db")
    cfg.embedding.dim = 4
    return cfg


@pytest.fixture
def embed():
    """A dummy 4-dimensional embedding (small, fast)."""
    return [0.1, 0.2, 0.3, 0.4]


def _make_record(memory_id: str = "mem_test_001", content: str = "Test content."):
    from llmkg.db import MemoryRecord
    import hashlib
    return MemoryRecord(
        memory_id=memory_id,
        md_path=f"/tmp/{memory_id}.md",
        title="Test Memory",
        content=content,
        mem_type="memory",
        categories=["decision"],
        tags=["test-tag"],
        session_id="session_001",
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        embed_model_ver="test-embed-v1",
        created_at="2026-01-01T00:00:00+00:00",
        embedding=[0.1, 0.2, 0.3, 0.4],
    )


def test_schema_creation(db_config):
    """MemoryDB initialises without error and creates schema."""
    from llmkg.db import MemoryDB
    with MemoryDB(db_config) as db:
        # verify tables via sqlite master
        rows = db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        names = {r[0] for r in rows}
    assert "mem_meta" in names
    assert "mem_fts" in names


def test_insert_and_get_by_id(db_config):
    """insert() + get_by_id() round-trips correctly."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        found = db.get_by_id("mem_test_001")
    assert found is not None
    assert found["id"] == "mem_test_001"
    assert found["title"] == "Test Memory"
    assert found["importance"] == 3


def test_is_duplicate_true(db_config):
    """is_duplicate() returns True for an already-stored content hash."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        assert db.is_duplicate(record.content_hash) is True


def test_is_duplicate_false(db_config):
    """is_duplicate() returns False for an unseen hash."""
    from llmkg.db import MemoryDB
    with MemoryDB(db_config) as db:
        assert db.is_duplicate("deadbeef" * 8) is False


def test_delete(db_config):
    """delete() removes a record; get_by_id() returns None afterwards."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        deleted = db.delete("mem_test_001")
        assert deleted is True
        assert db.get_by_id("mem_test_001") is None


def test_delete_nonexistent_returns_false(db_config):
    from llmkg.db import MemoryDB
    with MemoryDB(db_config) as db:
        assert db.delete("does_not_exist") is False


def test_get_stale_vectors_empty(db_config):
    """get_stale_vectors() returns empty list when all are current version."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        stale = db.get_stale_vectors("test-embed-v1")
    assert stale == []


def test_get_stale_vectors_detects_mismatch(db_config):
    """get_stale_vectors() flags records with a different embed model version."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        stale = db.get_stale_vectors("new-embed-v2")
    assert len(stale) == 1
    assert stale[0]["id"] == "mem_test_001"


def test_list_memories_returns_inserted(db_config):
    """list_memories() returns the inserted record."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        rows = db.list_memories(limit=10)
    assert any(r["id"] == "mem_test_001" for r in rows)


def test_count(db_config):
    """count() returns correct number of active memories."""
    from llmkg.db import MemoryDB
    with MemoryDB(db_config) as db:
        assert db.count() == 0
        db.insert(_make_record("mem_001"))
        db.insert(_make_record("mem_002", "Different content."))
        assert db.count() == 2


def test_update_status(db_config):
    """update_status() sets status column and get_by_id reflects change."""
    from llmkg.db import MemoryDB
    record = _make_record()
    with MemoryDB(db_config) as db:
        db.insert(record)
        db.update_status("mem_test_001", "superseded", "2026-06-01T00:00:00+00:00")
        found = db.get_by_id("mem_test_001")
    assert found["status"] == "superseded"
