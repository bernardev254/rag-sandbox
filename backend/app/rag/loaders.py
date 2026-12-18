"""Load regulatory knowledge sources into plain text plus provenance metadata."""

from __future__ import annotations

import asyncio
import html
import re
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from app.core.errors import KnowledgeIngestionError
from app.extraction.pdf import extract_pdf

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", re.DOTALL)
_FRONT_MATTER_FIELD_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_MARKDOWN_EXTENSIONS = {".md", ".markdown"}
_TEXT_EXTENSIONS = {".txt"}
_HTML_EXTENSIONS = {".html", ".htm"}
_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_KNOWLEDGE_EXTENSIONS = frozenset(
    _MARKDOWN_EXTENSIONS | _TEXT_EXTENSIONS | _HTML_EXTENSIONS | _PDF_EXTENSIONS
)

_BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "tr",
    "section",
    "article",
    "header",
    "footer",
    "blockquote",
    "pre",
}
_SKIP_TAGS = {"script", "style", "noscript"}


@dataclass(frozen=True)
class LoadedKnowledgeDocument:
    source: str
    source_type: str
    title: str
    text: str
    jurisdiction: str | None = None
    url: str | None = None
    license: str | None = None
    effective_date: date | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


async def load_knowledge_document(
    path: Path,
    *,
    source: str | None = None,
) -> LoadedKnowledgeDocument:
    """Load a supported source file. Raises KnowledgeIngestionError on failure."""
    path, extension = _validate_path(path)
    source_name = source or path.name
    try:
        if extension in _PDF_EXTENSIONS:
            return await asyncio.to_thread(_load_pdf, path, source_name)
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
    except KnowledgeIngestionError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize filesystem/parser errors
        raise KnowledgeIngestionError(
            f"Failed to read knowledge source '{path.name}': {exc}",
            details={"source": str(path)},
        ) from exc

    if not raw.strip():
        raise KnowledgeIngestionError(
            f"Knowledge source is empty: {path.name}", details={"source": str(path)}
        )

    if extension in _MARKDOWN_EXTENSIONS:
        return _load_markdown(path, source_name, raw)
    if extension in _HTML_EXTENSIONS:
        return _load_html(path, source_name, raw)
    return _load_text(path, source_name, raw)


def _validate_path(path: Path) -> tuple[Path, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise KnowledgeIngestionError(f"Knowledge source not found: {resolved}")

    extension = resolved.suffix.lower()
    if extension not in SUPPORTED_KNOWLEDGE_EXTENSIONS:
        raise KnowledgeIngestionError(
            f"Unsupported knowledge source type '{extension or resolved.name}'.",
            details={
                "source": str(resolved),
                "supported": sorted(SUPPORTED_KNOWLEDGE_EXTENSIONS),
            },
        )
    return resolved, extension


def _load_markdown(path: Path, source: str, raw: str) -> LoadedKnowledgeDocument:
    front_matter, body = _split_front_matter(raw)
    title = _front_matter_text(front_matter, "title") or _first_markdown_heading(body)
    return LoadedKnowledgeDocument(
        source=source,
        source_type="markdown",
        title=title or path.stem,
        text=body,
        jurisdiction=_front_matter_text(front_matter, "jurisdiction"),
        url=_front_matter_text(front_matter, "url"),
        license=_front_matter_text(front_matter, "license"),
        effective_date=_parse_effective_date(front_matter),
        metadata={
            "extension": path.suffix.lower(),
            "front_matter": front_matter,
        },
    )


def _load_text(path: Path, source: str, raw: str) -> LoadedKnowledgeDocument:
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    return LoadedKnowledgeDocument(
        source=source,
        source_type="text",
        title=first_line[:200] or path.stem,
        text=raw,
        metadata={"extension": path.suffix.lower()},
    )


def _load_html(path: Path, source: str, raw: str) -> LoadedKnowledgeDocument:
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    parser.close()
    text = parser.text()
    if not text.strip():
        raise KnowledgeIngestionError(
            f"Knowledge source has no extractable text: {path.name}",
            details={"source": str(path)},
        )
    return LoadedKnowledgeDocument(
        source=source,
        source_type="html",
        title=parser.title or path.stem,
        text=text,
        metadata={"extension": path.suffix.lower()},
    )


def _load_pdf(path: Path, source: str) -> LoadedKnowledgeDocument:
    try:
        extracted = extract_pdf(path.read_bytes())
    except Exception as exc:  # noqa: BLE001
        raise KnowledgeIngestionError(
            f"Failed to parse knowledge PDF '{path.name}': {exc}",
            details={"source": str(path)},
        ) from exc

    parts = [f"## Page {page.number}\n\n{page.text.strip()}" for page in extracted.pages]
    text = "\n\n".join(part for part in parts if part.strip())
    if not text.strip():
        raise KnowledgeIngestionError(
            f"Knowledge PDF has no extractable text: {path.name}",
            details={"source": str(path)},
        )
    return LoadedKnowledgeDocument(
        source=source,
        source_type="pdf",
        title=extracted.title or path.stem,
        text=text,
        metadata={
            "extension": ".pdf",
            "page_count": extracted.page_count,
            **extracted.metadata,
        },
    )


def _split_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER_RE.match(raw)
    if match is None:
        return {}, raw

    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        field_match = _FRONT_MATTER_FIELD_RE.match(line)
        if field_match is None:
            continue
        fields[field_match.group(1).lower()] = _clean_value(field_match.group(2))
    return fields, raw[match.end() :]


def _clean_value(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _front_matter_text(front_matter: dict[str, str], key: str) -> str | None:
    value = front_matter.get(key)
    return value or None


def _parse_effective_date(front_matter: dict[str, str]) -> date | None:
    raw = front_matter.get("effective_date")
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _first_markdown_heading(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().rstrip("#").strip()
            if heading:
                return heading
    return None


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0

    @property
    def title(self) -> str:
        return " ".join("".join(self.title_parts).split())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
            return
        if re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
            return
        if re.fullmatch(r"h[1-6]", tag) or tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        self.parts.append(html.unescape(data))

    def text(self) -> str:
        joined = "".join(self.parts)
        joined = re.sub(r"[ \t\f\v]+", " ", joined)
        joined = re.sub(r" *\n *", "\n", joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()
