"""Tests for deterministic knowledge chunking."""

from __future__ import annotations

import pytest

from app.rag.chunking import ChunkingConfig, chunk_document


def test_chunking_tracks_heading_paths_and_is_deterministic():
    text = """# Reference Guide

Introductory text about a reference topic.

## Section One

A reader may request details. The guide must provide them.

### Timing

The guide must respond within thirty days.

## Section Two

Additional procedures are described here.
"""
    config = ChunkingConfig(max_chars=220, overlap_chars=40)

    first = chunk_document(text, source="reference.md", config=config)
    second = chunk_document(text, source="reference.md", config=config)

    assert first
    assert [(chunk.index, chunk.section, chunk.point_id) for chunk in first] == [
        (chunk.index, chunk.section, chunk.point_id) for chunk in second
    ]
    assert all(chunk.char_count <= config.max_chars for chunk in first)
    assert [chunk.section for chunk in first] == [
        "Reference Guide",
        "Reference Guide > Section One",
        "Reference Guide > Section One > Timing",
        "Reference Guide > Section Two",
    ]
    assert (
        first[1].embedding_text("Reference").startswith("Reference\nReference Guide > Section One")
    )


def test_chunking_respects_overlap_and_max_size():
    text = " ".join(f"Sentence {number} explains a reference detail." for number in range(80))
    config = ChunkingConfig(max_chars=300, overlap_chars=90)

    chunks = chunk_document(text, source="rights.txt", config=config)

    assert len(chunks) > 1
    assert all(chunk.char_count <= config.max_chars for chunk in chunks)
    assert any(
        " ".join(previous.text.split()[-4:]) in current.text
        for previous, current in zip(chunks, chunks[1:], strict=False)
    )


def test_chunking_hard_splits_a_long_unpunctuated_paragraph():
    chunks = chunk_document(
        "word " * 600,
        source="long.txt",
        config=ChunkingConfig(max_chars=250, overlap_chars=50),
    )

    assert len(chunks) > 1
    assert all(chunk.char_count <= 250 for chunk in chunks)


def test_chunking_does_not_treat_headings_inside_code_fences_as_sections():
    text = """# Real Heading

```text
# not a heading
```

Body text.
"""
    chunks = chunk_document(text, source="code.md")

    assert len(chunks) == 1
    assert chunks[0].section == "Real Heading"
    assert "# not a heading" in chunks[0].text


def test_chunking_returns_empty_for_blank_text():
    assert chunk_document("  \n\n ", source="blank.md") == []


@pytest.mark.parametrize(
    ("max_chars", "overlap_chars"),
    [
        (100, 0),
        (300, -1),
        (300, 300),
    ],
)
def test_chunking_rejects_invalid_sizes(max_chars, overlap_chars):
    with pytest.raises(ValueError):
        ChunkingConfig(max_chars=max_chars, overlap_chars=overlap_chars)
