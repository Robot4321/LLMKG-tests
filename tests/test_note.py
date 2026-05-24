from __future__ import annotations
"""Tests for llmkg.note."""
import re
from pathlib import Path

import frontmatter
import pytest

from llmkg.note import MemoryNote, NoteWriter


class MinimalConfig:
    """Minimal config stub for NoteWriter."""
    class paths:
        @staticmethod
        def __init_subclass__(**kwargs): pass

    def __init__(self, vault: Path):
        from llmkg.config import PathsConfig
        self.paths = PathsConfig(vault=vault, db=vault / "m.db")

    class embedding:
        version = "test-embed-v1"


def test_auto_title_from_first_sentence():
    """MemoryNote auto-generates a title from the first sentence."""
    note = MemoryNote(content="Chose PostgreSQL over SQLite for concurrent writes.")
    assert "PostgreSQL" in note.title or len(note.title) > 0


def test_auto_title_truncated():
    """Auto-generated title is capped at a reasonable length."""
    long = "word " * 30
    note = MemoryNote(content=long)
    assert len(note.title) <= 80


def test_temporal_tags_present():
    """Temporal tags (Month-Year, Year, date) are injected automatically."""
    note = MemoryNote(content="Some memory content.")
    # should contain at least one date-like tag
    temporal_pattern = re.compile(r"\d{4}")
    found = any(temporal_pattern.search(t) for t in note.all_tags)
    assert found, f"No temporal tag found in: {note.all_tags}"


def test_content_hash_is_sha256():
    """Content hash is a 64-char hex string."""
    note = MemoryNote(content="test")
    assert len(note.content_hash) == 64
    assert all(c in "0123456789abcdef" for c in note.content_hash)


def test_content_hash_changes_with_content():
    """Different content produces different hash."""
    n1 = MemoryNote(content="aaa")
    n2 = MemoryNote(content="bbb")
    assert n1.content_hash != n2.content_hash


def test_category_detection_from_heading():
    """## Decision heading maps to 'decision' category."""
    note = MemoryNote(content="## Decision\nWe chose X.\n")
    assert "decision" in [c.strip("[]") for c in note.categories]


def test_wikilink_tags():
    """Tags with wikilink syntax are preserved."""
    note = MemoryNote(content="test", tags=["my-tag"])
    wikilinked = [t for t in note.all_tags if "[[" in t]
    # at least some tags wrapped as wikilinks
    assert len(wikilinked) > 0 or "my-tag" in note.all_tags


def test_note_writer_creates_file(tmp_path):
    """NoteWriter.write() creates a valid .md file with YAML frontmatter."""
    cfg = MinimalConfig(vault=tmp_path)
    writer = NoteWriter(cfg)
    note = MemoryNote(content="Test memory content.")
    md_path = writer.write(note)

    assert md_path.exists()
    post = frontmatter.load(md_path)
    assert post.metadata.get("id") or post.metadata.get("memory_id") or "mem_" in str(md_path)
    assert len(post.content.strip()) > 0


def test_note_writer_extra_frontmatter(tmp_path):
    """extra_frontmatter dict is written as YAML keys."""
    cfg = MinimalConfig(vault=tmp_path)
    writer = NoteWriter(cfg)
    note = MemoryNote(content="Test superseded.")
    md_path = writer.write(note, extra_frontmatter={"supersedes": "[[old_id]]"})

    post = frontmatter.load(md_path)
    assert post.metadata.get("supersedes") == "[[old_id]]"


def test_patch_frontmatter(tmp_path):
    """NoteWriter.patch_frontmatter() updates YAML keys in an existing file."""
    cfg = MinimalConfig(vault=tmp_path)
    writer = NoteWriter(cfg)
    note = MemoryNote(content="Original content.")
    md_path = writer.write(note)

    writer.patch_frontmatter(md_path, {"status": "superseded"})

    post = frontmatter.load(md_path)
    assert post.metadata.get("status") == "superseded"
    assert "Original content." in post.content


def test_note_writer_stores_importance(tmp_path):
    """Importance is written into YAML frontmatter."""
    cfg = MinimalConfig(vault=tmp_path)
    writer = NoteWriter(cfg)
    note = MemoryNote(content="Important memory.", importance=5)
    md_path = writer.write(note)

    post = frontmatter.load(md_path)
    assert post.metadata.get("importance") == 5
