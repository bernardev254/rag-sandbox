"""Live Jina integration smoke test (opt-in)."""

from __future__ import annotations

import os

import pytest

from app.services.jina import JinaEmbeddingProvider, JinaRerankerProvider

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION_TESTS") != "1" or not os.getenv("JINA_API_KEY"),
        reason="Set RUN_INTEGRATION_TESTS=1 and JINA_API_KEY to run live Jina tests.",
    ),
]


async def test_jina_embedding_smoke():
    provider = JinaEmbeddingProvider(
        api_key=os.environ["JINA_API_KEY"],
        model=os.getenv("JINA_EMBEDDING_MODEL", "jina-embeddings-v3"),
    )
    try:
        vector = await provider.embed_query("Reference document concepts")
        assert isinstance(vector, list)
        assert all(isinstance(value, float) for value in vector)
        assert len(vector) > 0
    finally:
        await provider.aclose()


async def test_jina_rerank_smoke():
    provider = JinaRerankerProvider(
        api_key=os.environ["JINA_API_KEY"],
        model=os.getenv("JINA_RERANKER_MODEL", "jina-reranker-v2-base-multilingual"),
    )
    documents = [
        "Reference documents require accurate metadata.",
        "Cats are mammals.",
    ]
    try:
        results = await provider.rerank("document metadata accuracy", documents)
        assert results
        assert results[0].index == 0
    finally:
        await provider.aclose()
