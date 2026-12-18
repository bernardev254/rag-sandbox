"""Test doubles for the RAG ingestion pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.services.interfaces import RerankResult, SearchHit, VectorPoint


class FakeEmbeddingProvider:
    model = "fake-embedding"

    def __init__(self, dimensions: int = 4) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []
        self.closed = False

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [
            [float((len(text) + offset) % 11) for offset in range(self.dimensions)]
            for text in texts
        ]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def aclose(self) -> None:
        self.closed = True


class FakeVectorStore:
    def __init__(self) -> None:
        self.points: dict[str, VectorPoint] = {}
        self.deleted: list[str] = []
        self.collection_sizes: list[int] = []
        self.closed = False
        self.dense_hits: list[SearchHit] = []
        self.lexical_hits: list[SearchHit] = []
        self.dense_filters: list[Any] = []
        self.lexical_filters: list[Any] = []
        self.dense_vectors: list[list[float]] = []
        self.lexical_queries: list[str] = []

    async def ensure_collection(self, vector_size: int) -> None:
        self.collection_sizes.append(vector_size)

    async def upsert(self, points: Sequence[VectorPoint]) -> None:
        for point in points:
            self.points[point.id] = point

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        for point_id in point_ids:
            self.deleted.append(point_id)
            self.points.pop(point_id, None)

    async def set_payload(self, point_ids: Sequence[str], payload: dict[str, Any]) -> None:
        for point_id in point_ids:
            point = self.points.get(point_id)
            if point is None:
                continue
            merged = dict(point.payload)
            merged.update(payload)
            self.points[point_id] = VectorPoint(
                id=point.id,
                vector=list(point.vector),
                payload=merged,
                sparse_text=point.sparse_text,
            )

    async def retrieve_points(self, point_ids: Sequence[str]) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for point_id in point_ids:
            point = self.points.get(str(point_id))
            if point is None:
                continue
            hits.append(SearchHit(id=point.id, score=1.0, payload=dict(point.payload)))
        return hits

    async def search_dense(
        self,
        vector: Sequence[float],
        *,
        limit: int = 10,
        query_filter: Any = None,
    ) -> list[SearchHit]:
        self.dense_vectors.append(list(vector))
        self.dense_filters.append(query_filter)
        return self.dense_hits[:limit]

    async def search_lexical(
        self,
        text: str,
        *,
        limit: int = 10,
        query_filter: Any = None,
    ) -> list[SearchHit]:
        self.lexical_queries.append(text)
        self.lexical_filters.append(query_filter)
        return self.lexical_hits[:limit]

    async def aclose(self) -> None:
        self.closed = True


class FakeRerankerProvider:
    model = "fake-reranker"

    def __init__(
        self,
        results: list[RerankResult] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results
        self.error = error
        self.calls: list[tuple[str, list[str], int | None]] = []
        self.closed = False

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        self.calls.append((query, list(documents), top_n))
        if self.error is not None:
            raise self.error
        if self.results is not None:
            return self.results[:top_n] if top_n is not None else self.results
        return [
            RerankResult(index=index, score=float(len(documents) - index))
            for index in range(len(documents))
        ]

    async def aclose(self) -> None:
        self.closed = True


def search_hit(
    chunk_id: str,
    *,
    score: float = 1.0,
    text: str | None = None,
    **payload: Any,
) -> SearchHit:
    return SearchHit(
        id=f"point-{chunk_id}",
        score=score,
        payload={"chunk_id": chunk_id, "text": text or f"text for {chunk_id}", **payload},
    )
