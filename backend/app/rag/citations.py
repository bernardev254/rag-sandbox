"""Convert retrieval candidates into citation-ready API models."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any

from app.rag.retrieval import RetrievalCandidate
from app.schemas.knowledge import RagSearchResult, RagSearchScores


def citation_from_candidate(candidate: RetrievalCandidate) -> RagSearchResult:
    """Map a retrieval candidate's trusted payload into a citation model."""
    payload = candidate.payload
    return RagSearchResult(
        document_id=_uuid(payload.get("document_id")),
        chunk_id=candidate.chunk_id,
        source=str(payload.get("source") or ""),
        source_type=str(payload.get("source_type") or ""),
        title=str(payload.get("title") or ""),
        section=str(payload.get("section") or ""),
        domain=_optional_text(payload.get("domain")),
        document_type=_optional_text(payload.get("document_type")),
        language=_optional_text(payload.get("language")),
        jurisdiction=_optional_text(payload.get("jurisdiction")),
        url=_optional_text(payload.get("url")),
        license=_optional_text(payload.get("license")),
        effective_date=_date(payload.get("effective_date")),
        page=_integer(payload.get("page")),
        chunk_index=_integer(payload.get("chunk_index")) or 0,
        text=str(payload.get("text") or ""),
        scores=RagSearchScores(
            dense_score=candidate.dense_score,
            lexical_score=candidate.lexical_score,
            dense_rank=candidate.dense_rank,
            lexical_rank=candidate.lexical_rank,
            rrf_score=candidate.rrf_score,
            rerank_score=candidate.rerank_score,
        ),
    )


def _uuid(value: Any) -> uuid.UUID | None:
    if not value:
        return None
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


def _date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _integer(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_text(value: Any) -> str | None:
    return str(value) if value else None
