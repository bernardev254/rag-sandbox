"""Hybrid legal-knowledge retrieval: dense + BM25, RRF, and reranking."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from app.core.errors import ConfigurationError, ServiceUnavailableError
from app.services.interfaces import (
    EmbeddingProvider,
    RerankerProvider,
    SearchFilter,
    SearchHit,
    VectorStore,
)

logger = logging.getLogger("rag_sandbox.retrieval")


@dataclass
class RetrievalCandidate:
    chunk_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    dense_score: float | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievalDiagnostics:
    query_id: str
    rrf_k: int
    dense_candidates: int
    lexical_candidates: int
    fused_candidates: int
    reranked: bool
    degraded: bool
    degraded_reason: str | None
    dense_ms: float
    lexical_ms: float
    rerank_ms: float | None
    total_ms: float


@dataclass(frozen=True)
class RetrievalOutcome:
    query: str
    candidates: list[RetrievalCandidate]
    diagnostics: RetrievalDiagnostics


class KnowledgeRetrievalService:
    """Run dense and BM25 retrieval, fuse ranks, then optionally rerank."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        reranker_provider: RerankerProvider | None,
        vector_store: VectorStore,
        *,
        dense_limit: int = 20,
        lexical_limit: int = 20,
        fusion_limit: int = 30,
        rerank_limit: int = 20,
        rrf_k: int = 60,
        rerank_enabled: bool = True,
    ) -> None:
        if min(dense_limit, lexical_limit, fusion_limit, rerank_limit) < 1:
            raise ValueError("retrieval limits must be positive")
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.embedding_provider = embedding_provider
        self.reranker_provider = reranker_provider
        self.vector_store = vector_store
        self.dense_limit = dense_limit
        self.lexical_limit = lexical_limit
        self.fusion_limit = fusion_limit
        self.rerank_limit = rerank_limit
        self.rrf_k = rrf_k
        self.rerank_enabled = rerank_enabled
        self._collection_size: int | None = None

    async def search(
        self,
        query: str,
        *,
        limit: int = 8,
        filters: SearchFilter | None = None,
        rerank: bool | None = None,
    ) -> RetrievalOutcome:
        if limit < 1:
            raise ValueError("limit must be positive")

        started = time.perf_counter()
        query_id = uuid.uuid4().hex
        should_rerank = self.rerank_enabled if rerank is None else rerank
        # Filters are supplied by the sandbox service and remain server-controlled.
        effective_filters = filters

        vector = await self.embedding_provider.embed_query(query)
        await self._ensure_collection(len(vector))

        (dense_hits, dense_ms), (lexical_hits, lexical_ms) = await asyncio.gather(
            _timed(
                self.vector_store.search_dense(
                    vector, limit=self.dense_limit, query_filter=effective_filters
                )
            ),
            _timed(
                self.vector_store.search_lexical(
                    query, limit=self.lexical_limit, query_filter=effective_filters
                )
            ),
        )

        fused = rrf_fuse(dense_hits, lexical_hits, k=self.rrf_k)
        fused_candidates = len(fused)
        pool = fused[: self.fusion_limit]

        reranked = False
        degraded = False
        degraded_reason: str | None = None
        rerank_ms: float | None = None

        if should_rerank and pool:
            if self.reranker_provider is None:
                raise ConfigurationError(
                    "Jina reranking is enabled but no reranker provider is configured.",
                    details={"missing": ["JINA_API_KEY", "JINA_RERANKER_MODEL"]},
                )
            rerank_started = time.perf_counter()
            try:
                pool = await self._rerank(query, pool)
            except ServiceUnavailableError as exc:
                degraded = True
                degraded_reason = exc.code
                logger.warning(
                    "rag_rerank_degraded",
                    extra={"event": "rag_rerank_degraded", "detail": exc.code},
                )
            else:
                reranked = True
            finally:
                rerank_ms = round((time.perf_counter() - rerank_started) * 1000, 3)

        candidates = pool[:limit]
        total_ms = round((time.perf_counter() - started) * 1000, 3)
        diagnostics = RetrievalDiagnostics(
            query_id=query_id,
            rrf_k=self.rrf_k,
            dense_candidates=len(dense_hits),
            lexical_candidates=len(lexical_hits),
            fused_candidates=fused_candidates,
            reranked=reranked,
            degraded=degraded,
            degraded_reason=degraded_reason,
            dense_ms=dense_ms,
            lexical_ms=lexical_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
        )
        logger.info(
            "rag_search_completed",
            extra={
                "event": "rag_search_completed",
                "detail": query_id,
                "duration_ms": total_ms,
                "result_count": len(candidates),
                "dense_candidates": len(dense_hits),
                "lexical_candidates": len(lexical_hits),
                "reranked": reranked,
                "degraded": degraded,
            },
        )
        return RetrievalOutcome(query=query, candidates=candidates, diagnostics=diagnostics)

    async def dense_search(
        self,
        query: str,
        *,
        limit: int | None = None,
        filters: SearchFilter | None = None,
    ) -> list[RetrievalCandidate]:
        """Dense-only ranked candidates, used by the retrieval evaluation."""
        vector = await self.embedding_provider.embed_query(query)
        await self._ensure_collection(len(vector))
        hits = await self.vector_store.search_dense(
            vector, limit=limit or self.dense_limit, query_filter=filters
        )
        return _rank_hits(hits, lexical=False)

    async def lexical_search(
        self,
        query: str,
        *,
        limit: int | None = None,
        filters: SearchFilter | None = None,
    ) -> list[RetrievalCandidate]:
        """BM25-only ranked candidates, used by the retrieval evaluation."""
        hits = await self.vector_store.search_lexical(
            query, limit=limit or self.lexical_limit, query_filter=filters
        )
        return _rank_hits(hits, lexical=True)

    async def _ensure_collection(self, vector_size: int) -> None:
        if self._collection_size == vector_size:
            return
        await self.vector_store.ensure_collection(vector_size)
        self._collection_size = vector_size

    async def _rerank(
        self, query: str, candidates: list[RetrievalCandidate]
    ) -> list[RetrievalCandidate]:
        reranker = self.reranker_provider
        if reranker is None:
            raise ConfigurationError("No reranker provider is configured.")
        results = await reranker.rerank(
            query,
            [_candidate_text(candidate) for candidate in candidates],
            top_n=min(self.rerank_limit, len(candidates)),
        )

        reranked: list[tuple[int, RetrievalCandidate]] = []
        for result in results:
            if result.index < 0 or result.index >= len(candidates):
                raise ServiceUnavailableError(
                    "Reranker returned an out-of-range document index.",
                    code="jina_rerank_failed",
                )
            reranked.append(
                (result.index, replace(candidates[result.index], rerank_score=result.score))
            )
        reranked.sort(key=lambda item: (-(item[1].rerank_score or 0.0), item[0]))
        return [candidate for _, candidate in reranked]


def rrf_fuse(
    dense_hits: list[SearchHit],
    lexical_hits: list[SearchHit],
    *,
    k: int = 60,
) -> list[RetrievalCandidate]:
    """Fuse two ranked lists with Reciprocal Rank Fusion, deduplicated by chunk ID."""
    if k < 1:
        raise ValueError("RRF k must be positive")

    candidates: dict[str, RetrievalCandidate] = {}

    def merge(hits: list[SearchHit], *, lexical: bool) -> None:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = _chunk_id(hit)
            candidate = candidates.setdefault(
                chunk_id, RetrievalCandidate(chunk_id=chunk_id, payload=hit.payload)
            )
            candidate.rrf_score += 1.0 / (k + rank)
            if lexical:
                candidate.lexical_score = hit.score
                candidate.lexical_rank = rank
            else:
                candidate.dense_score = hit.score
                candidate.dense_rank = rank

    merge(dense_hits, lexical=False)
    merge(lexical_hits, lexical=True)
    return sorted(
        candidates.values(),
        key=lambda candidate: (
            -candidate.rrf_score,
            -(candidate.dense_score if candidate.dense_score is not None else float("-inf")),
            -(candidate.lexical_score if candidate.lexical_score is not None else float("-inf")),
            candidate.chunk_id,
        ),
    )


def _rank_hits(hits: list[SearchHit], *, lexical: bool) -> list[RetrievalCandidate]:
    candidates = []
    for rank, hit in enumerate(hits, start=1):
        candidate = RetrievalCandidate(
            chunk_id=_chunk_id(hit),
            payload=hit.payload,
            rrf_score=1.0 / rank,
        )
        if lexical:
            candidate.lexical_score = hit.score
            candidate.lexical_rank = rank
        else:
            candidate.dense_score = hit.score
            candidate.dense_rank = rank
        candidates.append(candidate)
    return candidates


def _chunk_id(hit: SearchHit) -> str:
    return str(hit.payload.get("chunk_id") or hit.id)


def _candidate_text(candidate: RetrievalCandidate) -> str:
    return str(candidate.payload.get("text") or "")


async def _timed(awaitable: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    result = await awaitable
    return result, round((time.perf_counter() - started) * 1000, 3)
