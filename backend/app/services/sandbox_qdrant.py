"""Compatibility alias: the standalone app uses one independent collection."""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.services.qdrant import QdrantVectorStore


def get_sandbox_vector_store(settings: Settings | None = None) -> QdrantVectorStore:
    settings = settings or get_settings()
    settings.ensure_qdrant()
    return QdrantVectorStore(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection=settings.qdrant_collection_name,
        dense_vector_name=settings.qdrant_dense_vector_name,
        sparse_vector_name=settings.qdrant_sparse_vector_name,
        bm25_model=settings.qdrant_bm25_model,
    )
