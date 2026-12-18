"""Deterministic, section-aware chunking for regulatory text."""

from __future__ import annotations

import hashlib
import re
import textwrap
import uuid
from dataclasses import dataclass

CHUNK_NAMESPACE = uuid.UUID("7b1c3f9e-5f1e-4b8e-9f1a-3d2c6e8a4b10")

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ChunkingConfig:
    """Character-based chunk sizing.

    Chunk boundaries are deterministic for the same input and configuration.
    """

    max_chars: int = 1200
    overlap_chars: int = 180

    def __post_init__(self) -> None:
        if self.max_chars < 200:
            raise ValueError("max_chars must be at least 200")
        if self.overlap_chars < 0:
            raise ValueError("overlap_chars cannot be negative")
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")


@dataclass(frozen=True)
class TextChunk:
    index: int
    section: str
    text: str
    char_count: int
    point_id: uuid.UUID

    def embedding_text(self, title: str) -> str:
        """Text sent to the embedder, including title and section context."""
        prefix = title.strip()
        if self.section and self.section != "Document":
            prefix = f"{prefix}\n{self.section}" if prefix else self.section
        return f"{prefix}\n\n{self.text}" if prefix else self.text


def chunk_document(
    text: str,
    *,
    source: str,
    config: ChunkingConfig | None = None,
    version_salt: str = "",
) -> list[TextChunk]:
    """Split a document into deterministic, citation-ready chunks.

    ``version_salt`` makes point IDs unique per document version so a new
    version never collides with points from a previously published version.
    """
    config = config or ChunkingConfig()
    normalized = _normalize_text(text)
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    for section, body in _split_sections(normalized):
        for chunk_text in _chunk_section(body, config):
            digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
            section_name = section[:1024]
            point_id = uuid.uuid5(
                CHUNK_NAMESPACE,
                f"{source}|{version_salt}|{section_name}|{len(chunks)}|{digest}",
            )
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    section=section_name,
                    text=chunk_text,
                    char_count=len(chunk_text),
                    point_id=point_id,
                )
            )
    return chunks


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    normalized = normalized.lstrip("\ufeff")
    normalized = _BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown headings into (heading path, body) sections."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(title for _, title in stack) or "Document", content))
        body.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            body.append(line)
            continue

        match = None if in_fence else _HEADING_RE.match(stripped)
        if match is None:
            body.append(line)
            continue

        flush()
        level = len(match.group(1))
        title = " ".join(match.group(2).split())
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

    flush()
    return sections


def _chunk_section(body: str, config: ChunkingConfig) -> list[str]:
    units = _split_units(body, config.max_chars)
    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        if current and current_len + 1 + len(unit) > config.max_chars:
            chunks.append(" ".join(current))
            budget = min(config.overlap_chars, config.max_chars - len(unit) - 1)
            current = _tail_units(current, max(budget, 0))
            current_len = _units_length(current)

        current.append(unit)
        current_len += len(unit) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_units(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        cleaned = " ".join(block.split())
        if not cleaned:
            continue
        for sentence in _SENTENCE_RE.split(cleaned):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, max_chars))
    return units


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [
        " ".join(line.split())
        for line in textwrap.wrap(
            text,
            width=max_chars,
            break_long_words=True,
            break_on_hyphens=False,
            replace_whitespace=False,
        )
        if line.strip()
    ]


def _tail_units(units: list[str], budget: int) -> list[str]:
    if budget <= 0:
        return []
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        addition = len(unit) + (1 if tail else 0)
        if total + addition > budget:
            break
        tail.insert(0, unit)
        total += addition
    return tail


def _units_length(units: list[str]) -> int:
    return sum(len(unit) for unit in units) + max(0, len(units) - 1)
