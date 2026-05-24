from __future__ import annotations

from llmkg.chunker import MemoryChunker


def test_chunker_splits_sections_and_strips_footer():
    text = """# pH Sensor Selection

Some preamble text about this memory.

## Decision
Use DFRobot SEN0169-V2 pH sensor with PID loop at 30s interval.
Compared 3 sensors and kept this one.

## Learning
PID integral windup causes overshoot on peristaltic pumps.
Clamp I term at plus/minus 50.

## Pattern
Always calibrate at 2 buffer points.

---

## Categories
[[decision]] · [[learning]] · [[pattern]]

## Links
[[May-2025]] · [[pH]] · [[dosing]]
"""

    chunks = MemoryChunker.chunk(text)
    assert len(chunks) == 4
    assert [chunk.heading for chunk in chunks] == [
        "preamble",
        "Decision",
        "Learning",
        "Pattern",
    ]
    assert "Categories" not in [chunk.heading for chunk in chunks]
    assert "Links" not in [chunk.heading for chunk in chunks]


def test_chunker_returns_single_full_chunk_without_headings():
    chunks = MemoryChunker.chunk("Just simple note with no headings anywhere.")
    assert len(chunks) == 1
    assert chunks[0].heading == "full"
