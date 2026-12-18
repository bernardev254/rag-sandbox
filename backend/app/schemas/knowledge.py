"""Pydantic schemas for retrieval results."""

from __future__ import annotations

import uuid
from datetime import date

from pydantic import BaseModel, Field


class RagSearchScores(BaseModel):
    dense_score: float | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float
    rerank_score: float | None = None


class RagSearchResult(BaseModel):
    document_id: uuid.UUID | None = None
    chunk_id: str
    source: str
    source_type: str
    title: str
    section: str
    domain: str | None = None
    document_type: str | None = None
    language: str | None = None
    jurisdiction: str | None = None
    url: str | None = None
    license: str | None = None
    effective_date: date | None = None
    page: int | None = None
    chunk_index: int
    text: str
    scores: RagSearchScores = Field(default_factory=lambda: RagSearchScores(rrf_score=0.0))
