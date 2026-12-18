from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import fitz


@dataclass
class ExtractedPage:
    number: int
    text: str


@dataclass
class ExtractedPdf:
    pages: list[ExtractedPage]
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)


def extract_pdf(data: bytes) -> ExtractedPdf:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        pages = [
            ExtractedPage(number=i + 1, text=page.get_text("text") or "")
            for i, page in enumerate(doc)
        ]
        meta = dict(doc.metadata or {})
        title = (meta.get("title") or "").strip() or None
        # keep metadata JSON-friendly
        clean_meta = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool)) or v is None}
        return ExtractedPdf(pages=pages, title=title, metadata=clean_meta)
    finally:
        doc.close()
