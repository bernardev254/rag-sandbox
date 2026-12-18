"""Qdrant-backed vector store with dense and native BM25 retrieval.

The collection stores a named dense vector for semantic search and a named
sparse vector for Qdrant's server-side BM25 inference. Metadata filters use
exact keyword matches plus a datetime range for effective dates.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from app.core.errors import AppError, ConfigurationError, ServiceUnavailableError
from app.services.interfaces import SearchFilter, SearchHit, VectorPoint


class QdrantVectorStore:
    def __init__(
        self,
        *,
        url: str | None,
        api_key: str | None,
        collection: str,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "bm25",
        bm25_model: str = "qdrant/bm25",
    ) -> None:
        required = {
            "QDRANT_URL": url,
            "QDRANT_COLLECTION": collection,
            "QDRANT_DENSE_VECTOR_NAME": dense_vector_name,
            "QDRANT_SPARSE_VECTOR_NAME": sparse_vector_name,
            "QDRANT_BM25_MODEL": bm25_model,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ConfigurationError(
                "Qdrant is not configured. Missing required setting(s): " + ", ".join(missing),
                details={"missing": missing},
            )
        self.collection = collection
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name
        self.bm25_model = bm25_model
        self._client = AsyncQdrantClient(url=url, api_key=api_key)

    async def ensure_collection(self, vector_size: int) -> None:
        try:
            exists = await self._client.collection_exists(self.collection)
            if not exists:
                await self._client.create_collection(
                    collection_name=self.collection,
                    vectors_config={
                        self.dense_vector_name: qmodels.VectorParams(
                            size=vector_size, distance=qmodels.Distance.COSINE
                        )
                    },
                    sparse_vectors_config={
                        self.sparse_vector_name: qmodels.SparseVectorParams(
                            modifier=qmodels.Modifier.IDF
                        )
                    },
                )
                await self._ensure_payload_indexes()
                return

            info = await self._client.get_collection(self.collection)
            self._validate_collection(info, vector_size)
            # Idempotently ensure payload indexes exist on pre-existing collections
            # (e.g. sandbox isolation fields added after the collection was created).
            await self._ensure_payload_indexes()
        except AppError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize driver errors
            raise ServiceUnavailableError(
                f"Failed to ensure Qdrant collection: {exc}", code="qdrant_unavailable"
            ) from exc

    def _validate_collection(self, info: qmodels.CollectionInfo, vector_size: int) -> None:
        vectors = info.config.params.vectors
        sparse_vectors = info.config.params.sparse_vectors or {}
        dense_params = vectors.get(self.dense_vector_name) if isinstance(vectors, dict) else None
        if dense_params is None or dense_params.size != vector_size:
            raise ConfigurationError(
                (
                    f"Qdrant collection '{self.collection}' does not contain the required "
                    f"dense vector '{self.dense_vector_name}' with dimension {vector_size}. "
                    "Recreate the collection and re-run knowledge ingestion."
                ),
                code="qdrant_collection_incompatible",
                details={"collection": self.collection, "expected_vector_size": vector_size},
            )
        if self.sparse_vector_name not in sparse_vectors:
            raise ConfigurationError(
                (
                    f"Qdrant collection '{self.collection}' does not contain the required "
                    f"BM25 sparse vector '{self.sparse_vector_name}'. Recreate the collection "
                    "and re-run knowledge ingestion."
                ),
                code="qdrant_collection_incompatible",
                details={"collection": self.collection},
            )

    async def _ensure_payload_indexes(self) -> None:
        keyword_fields = (
            "source",
            "source_type",
            "jurisdiction",
            "document_id",
            "chunk_id",
            "version_id",
            "category",
            "lifecycle_status",
            # Sandbox isolation / traceability fields.
            "scope",
            "experiment_id",
            "owner_id",
            "config_fingerprint",
            "sandbox_document_id",
            "chunk_fingerprint",
        )
        for field_name in keyword_fields:
            await self._client.create_payload_index(
                collection_name=self.collection,
                field_name=field_name,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
        await self._client.create_payload_index(
            collection_name=self.collection,
            field_name="effective_date_ts",
            field_schema=qmodels.PayloadSchemaType.DATETIME,
        )
        await self._client.create_payload_index(
            collection_name=self.collection,
            field_name="retrieval_eligible",
            field_schema=qmodels.PayloadSchemaType.BOOL,
        )

    async def upsert(self, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        try:
            await self._client.upsert(
                collection_name=self.collection,
                points=[
                    qmodels.PointStruct(
                        id=point.id,
                        vector=self._point_vectors(point),
                        payload=point.payload,
                    )
                    for point in points
                ],
            )
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"Failed to upsert into Qdrant: {exc}", code="qdrant_unavailable"
            ) from exc

    def _point_vectors(self, point: VectorPoint) -> dict[str, Any]:
        vectors: dict[str, Any] = {self.dense_vector_name: list(point.vector)}
        sparse_text = point.sparse_text or str(point.payload.get("text") or "")
        if sparse_text.strip():
            vectors[self.sparse_vector_name] = qmodels.Document(
                text=sparse_text,
                model=self.bm25_model,
            )
        return vectors

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        if not point_ids:
            return
        try:
            await self._client.delete(
                collection_name=self.collection,
                points_selector=qmodels.PointIdsList(points=list(point_ids)),
            )
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"Failed to delete from Qdrant: {exc}", code="qdrant_unavailable"
            ) from exc

    async def set_payload(self, point_ids: Sequence[str], payload: dict[str, Any]) -> None:
        if not point_ids:
            return
        try:
            await self._client.set_payload(
                collection_name=self.collection,
                payload=payload,
                points=list(point_ids),
            )
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"Failed to update Qdrant payload: {exc}", code="qdrant_unavailable"
            ) from exc

    async def retrieve_points(self, point_ids: Sequence[str]) -> list[SearchHit]:
        if not point_ids:
            return []
        try:
            records = await self._client.retrieve(
                collection_name=self.collection,
                ids=list(point_ids),
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"Failed to retrieve from Qdrant: {exc}", code="qdrant_unavailable"
            ) from exc
        return [
            SearchHit(id=str(record.id), score=1.0, payload=record.payload or {})
            for record in records
        ]

    async def search_dense(
        self,
        vector: Sequence[float],
        *,
        limit: int = 10,
        query_filter: SearchFilter | None = None,
    ) -> list[SearchHit]:
        return await self._query(
            query=list(vector),
            using=self.dense_vector_name,
            limit=limit,
            query_filter=query_filter,
        )

    async def search_lexical(
        self,
        text: str,
        *,
        limit: int = 10,
        query_filter: SearchFilter | None = None,
    ) -> list[SearchHit]:
        if not text.strip():
            return []
        return await self._query(
            query=qmodels.Document(text=text, model=self.bm25_model),
            using=self.sparse_vector_name,
            limit=limit,
            query_filter=query_filter,
        )

    async def _query(
        self,
        *,
        query: list[float] | qmodels.Document,
        using: str,
        limit: int,
        query_filter: SearchFilter | None,
    ) -> list[SearchHit]:
        try:
            response = await self._client.query_points(
                collection_name=self.collection,
                query=query,
                using=using,
                limit=limit,
                query_filter=self._build_filter(query_filter),
                with_payload=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise ServiceUnavailableError(
                f"Qdrant query failed: {exc}", code="qdrant_unavailable"
            ) from exc

        return [
            SearchHit(id=str(point.id), score=float(point.score), payload=point.payload or {})
            for point in response.points
        ]

    def _build_filter(self, search_filter: SearchFilter | None) -> qmodels.Filter | None:
        if search_filter is None:
            return None

        must: list[qmodels.FieldCondition] = []

        def add_match(key: str, value: str | None) -> None:
            if value:
                must.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchValue(value=value),
                    )
                )

        add_match("jurisdiction", search_filter.jurisdiction)
        add_match("source_type", search_filter.source_type)
        add_match("source", search_filter.source)
        add_match("document_id", search_filter.document_id)
        add_match("category", search_filter.category)
        add_match("lifecycle_status", search_filter.lifecycle_status)
        add_match("version_id", search_filter.version_id)
        # Sandbox isolation (server-controlled only).
        add_match("scope", search_filter.scope)
        add_match("experiment_id", search_filter.experiment_id)
        add_match("owner_id", search_filter.owner_id)
        add_match("config_fingerprint", search_filter.config_fingerprint)
        add_match("sandbox_document_id", search_filter.sandbox_document_id)
        if search_filter.retrieval_eligible is not None:
            must.append(
                qmodels.FieldCondition(
                    key="retrieval_eligible",
                    match=qmodels.MatchValue(value=search_filter.retrieval_eligible),
                )
            )

        if search_filter.effective_date_from or search_filter.effective_date_to:
            must.append(
                qmodels.FieldCondition(
                    key="effective_date_ts",
                    range=qmodels.DatetimeRange(
                        gte=_utc_start(search_filter.effective_date_from),
                        lte=_utc_start(search_filter.effective_date_to),
                    ),
                )
            )

        return qmodels.Filter(must=must) if must else None

    async def aclose(self) -> None:
        await self._client.close()


def _utc_start(value: date | None) -> datetime | None:
    if value is None:
        return None
    return datetime.combine(value, time.min, tzinfo=UTC)
