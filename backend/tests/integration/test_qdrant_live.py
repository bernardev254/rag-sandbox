"""Live Qdrant integration smoke test (opt-in)."""

from __future__ import annotations

import os
import uuid

import pytest

from app.services.qdrant import QdrantVectorStore

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION_TESTS") != "1" or not os.getenv("QDRANT_URL"),
        reason="Set RUN_INTEGRATION_TESTS=1 and QDRANT_URL to run live Qdrant tests.",
    ),
]


async def test_qdrant_dense_and_bm25_roundtrip():
    """Create a collection, upsert one point and read it back by both retrievers."""
    from app.services.interfaces import VectorPoint

    collection = f"rag_sandbox_it_{uuid.uuid4().hex[:12]}"
    store = QdrantVectorStore(
        url=os.environ["QDRANT_URL"],
        api_key=os.getenv("QDRANT_API_KEY"),
        collection=collection,
    )
    try:
        await store.ensure_collection(vector_size=4)
        point = VectorPoint(
            id="00000000-0000-0000-0000-000000000001",
            vector=[0.1] * 4,
            payload={"chunk_id": "chunk-1", "text": "Reference document concept"},
            sparse_text="Fair Credit Reporting Act\n\nreference document concepts",
        )
        await store.upsert([point])
        dense_hits = await store.search_dense([0.1] * 4, limit=1)
        assert dense_hits
        assert dense_hits[0].payload.get("chunk_id") == "chunk-1"
        lexical_hits = await store.search_lexical("reference document concepts", limit=1)
        assert lexical_hits
        assert lexical_hits[0].payload.get("chunk_id") == "chunk-1"
    finally:
        try:
            await store._client.delete_collection(collection_name=collection)
        finally:
            await store.aclose()
