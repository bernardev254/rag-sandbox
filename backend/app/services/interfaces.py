"""Service interfaces for external integrations.

These Protocols are the stable seams between RAG Sandbox and its providers. The
Jina and Qdrant adapters implement them today; additional LLM providers can be
added later without touching call sites.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class EmbeddedText:
    """An embedding paired with the text it was produced from."""

    text: str
    vector: list[float]


@dataclass(frozen=True)
class RerankResult:
    """A single reranking hit, referencing the input document by index."""

    index: int
    score: float
    document: str | None = None


@dataclass(frozen=True)
class VectorPoint:
    """A point to upsert into a vector store.

    ``sparse_text`` is indexed with the store's native lexical/BM25 capability
    when the backend supports it. ``payload["text"]`` remains the citation body.
    """

    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)
    sparse_text: str | None = None


@dataclass(frozen=True)
class SearchHit:
    """A retrieval result from a dense or lexical query."""

    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchFilter:
    """Backend-agnostic metadata filters for legal-knowledge retrieval."""

    jurisdiction: str | None = None
    source_type: str | None = None
    source: str | None = None
    document_id: str | None = None
    effective_date_from: date | None = None
    effective_date_to: date | None = None
    # Server-controlled publication policy filters (clients must not override).
    category: str | None = None
    lifecycle_status: str | None = None
    retrieval_eligible: bool | None = None
    version_id: str | None = None
    # Sandbox isolation filters (server-controlled only; never client-supplied).
    scope: str | None = None
    experiment_id: str | None = None
    owner_id: str | None = None
    config_fingerprint: str | None = None
    sandbox_document_id: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    """Text output and provider metadata from a generation call."""

    text: str
    model: str
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None


@runtime_checkable
class EmbeddingProvider(Protocol):
    model: str

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class RerankerProvider(Protocol):
    model: str

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class VectorStore(Protocol):
    async def ensure_collection(self, vector_size: int) -> None: ...

    async def upsert(self, points: Sequence[VectorPoint]) -> None: ...

    async def delete_points(self, point_ids: Sequence[str]) -> None: ...

    async def set_payload(self, point_ids: Sequence[str], payload: dict[str, Any]) -> None: ...

    async def retrieve_points(self, point_ids: Sequence[str]) -> list[SearchHit]: ...

    async def search_dense(
        self,
        vector: Sequence[float],
        *,
        limit: int = 10,
        query_filter: SearchFilter | None = None,
    ) -> list[SearchHit]: ...

    async def search_lexical(
        self,
        text: str,
        *,
        limit: int = 10,
        query_filter: SearchFilter | None = None,
    ) -> list[SearchHit]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class GenerationProvider(Protocol):
    model: str

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> GenerationResult: ...

    async def aclose(self) -> None: ...
