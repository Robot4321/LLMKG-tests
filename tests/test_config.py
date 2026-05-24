from __future__ import annotations
"""Tests for llmkg.config."""
import textwrap
from pathlib import Path

import pytest

from llmkg.config import Config


def test_defaults_when_no_file(tmp_path):
    """Config.load() on a missing path returns default values."""
    cfg = Config.load(tmp_path / "nonexistent.toml")
    assert cfg.server.base_url.startswith("http")
    assert cfg.embedding.dim > 0
    assert isinstance(cfg.paths.vault, Path)


def test_save_and_reload(tmp_path):
    """Config.save() + Config.load() roundtrip is lossless."""
    toml_path = tmp_path / "config.toml"
    cfg = Config.load(toml_path)
    cfg.server.base_url = "http://localhost:9999"
    cfg.embedding.dim = 768
    cfg.retrieval.time_decay = False
    cfg.retrieval.time_decay_halflife_days = 45
    cfg.consolidation.model_id = "qwen3-7b"
    cfg.consolidation.use_claude_cli = True
    cfg.consolidation.max_transcript_chars = 12345
    cfg.save(toml_path)

    cfg2 = Config.load(toml_path)
    assert cfg2.server.base_url == "http://localhost:9999"
    assert cfg2.embedding.dim == 768
    assert cfg2.retrieval.time_decay is False
    assert cfg2.retrieval.time_decay_halflife_days == 45
    assert cfg2.consolidation.model_id == "qwen3-7b"
    assert cfg2.consolidation.use_claude_cli is True
    assert cfg2.consolidation.max_transcript_chars == 12345


def test_load_valid_toml(tmp_path):
    """Config.load() parses well-formed TOML correctly."""
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        textwrap.dedent("""\
            [server]
            base_url = "http://ai.local:8080"
            api_key = "lm-studio"

            [embedding]
            model_id = "qwen3-embed"
            dim = 2048
            version = "qwen3-embed-v1"
            max_retries = 3
            retry_delay = 1.0

            [paths]
            vault = "~/Documents/MyVault"
            db = "~/Documents/MyVault/memories.db"
        """),
        encoding="utf-8",
    )
    cfg = Config.load(toml_path)
    assert cfg.server.base_url == "http://ai.local:8080"
    assert cfg.embedding.dim == 2048
    assert cfg.embedding.model_id == "qwen3-embed"


def test_path_expansion(tmp_path):
    """Tilde in path strings is expanded to absolute path."""
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        textwrap.dedent("""\
            [paths]
            vault = "~/myvault"
            db    = "~/myvault/m.db"
        """),
        encoding="utf-8",
    )
    cfg = Config.load(toml_path)
    assert not str(cfg.paths.vault).startswith("~")
    assert cfg.paths.vault.is_absolute()


def test_ensure_dirs_creates_subdirs(tmp_path):
    """Config.ensure_dirs() creates memories/, sessions/, index/ under vault."""
    toml_path = tmp_path / "config.toml"
    vault = tmp_path / "vault"
    toml_path.write_text(
        f'[paths]\nvault = "{vault}"\ndb = "{vault}/m.db"\n',
        encoding="utf-8",
    )
    cfg = Config.load(toml_path)
    cfg.ensure_dirs()

    assert cfg.paths.memories_dir.exists()
    assert cfg.paths.sessions_dir.exists()
    assert cfg.paths.index_dir.exists()
