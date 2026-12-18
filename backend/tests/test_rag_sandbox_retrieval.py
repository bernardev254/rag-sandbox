from __future__ import annotations

import io

import pytest

from tests.rag_helpers import (
    FakeEmbeddingProvider,
    FakeRerankerProvider,
    FakeVectorStore,
    search_hit,
)

pytestmark = pytest.mark.asyncio


async def _enable_roles(monkeypatch):
    monkeypatch.setenv("DEV_ADMIN_USER_IDS", "admin-1")
    monkeypatch.setenv("DEV_CURATOR_USER_IDS", "curator-1")
    monkeypatch.setenv("DEV_AUDITOR_USER_IDS", "auditor-1")
    from app.core.config import reset_settings

    reset_settings()


async def _create_indexed(api, monkeypatch, *, user="curator-1"):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": user}
    embedder = FakeEmbeddingProvider()
    sandbox_store = FakeVectorStore()
    prod_store = FakeVectorStore()
    reranker = FakeRerankerProvider()
    monkeypatch.setattr("app.services.providers.get_embedding_provider", lambda: embedder)
    monkeypatch.setattr("app.services.providers.get_reranker_provider", lambda: reranker)
    monkeypatch.setattr(
        "app.sandbox_rag.service.get_sandbox_vector_store", lambda settings=None: sandbox_store
    )
    monkeypatch.setattr("app.services.providers.get_vector_store", lambda: prod_store)

    resp = await api.post("/api/v1/sandbox/rag/experiments", headers=headers, json={"name": "R"})
    exp = resp.json()
    content = (
        b"# Reference\n\nA document may describe a topic.\n\n"
        b"## Alpha\n\nThe first section explains a process."
    )
    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/documents",
        headers=headers,
        files={"file": ("fcra.md", io.BytesIO(content), "text/markdown")},
        data={"source": "fcra.md", "jurisdiction": "US"},
    )
    doc = resp.json()
    idx = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}},
    )
    return {
        "headers": headers,
        "exp": exp,
        "doc": doc,
        "index": idx.json(),
        "embedder": embedder,
        "sandbox_store": sandbox_store,
        "prod_store": prod_store,
        "reranker": reranker,
    }


async def test_retrieve_dense_bm25_hybrid_and_rerank(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc, index = ctx["headers"], ctx["exp"], ctx["doc"], ctx["index"]
    store = ctx["sandbox_store"]

    # seed fake hits (store returns these regardless of query; we assert filters)
    store.dense_hits = [
        search_hit("c1", score=0.9, text="dense-a", section="A", source="fcra.md", chunk_index=0),
        search_hit("c2", score=0.8, text="dense-b", section="B", source="fcra.md", chunk_index=1),
    ]
    store.lexical_hits = [
        search_hit("c2", score=12.0, text="lex-b", section="B", source="fcra.md", chunk_index=1),
        search_hit("c3", score=9.0, text="lex-c", section="C", source="fcra.md", chunk_index=2),
    ]

    base = {
        "document_id": doc["id"],
        "index_fingerprint": index["index_fingerprint"],
        "query": "describe a topic",
        "top_k": 5,
    }

    dense = (
        await api.post(
            f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
            headers=headers,
            json={**base, "strategy": "dense"},
        )
    ).json()
    assert dense["strategy"] == "dense"
    assert dense["diagnostics"]["primary_score_type"] == "dense_cosine_similarity"
    assert dense["results"][0]["score_type"] == "dense_cosine_similarity"
    assert dense["results"][0]["dense_score"] == 0.9
    assert dense["results"][0]["bm25_score"] is None

    bm25 = (
        await api.post(
            f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
            headers=headers,
            json={**base, "strategy": "bm25"},
        )
    ).json()
    assert bm25["diagnostics"]["primary_score_type"] == "bm25_score"
    assert bm25["results"][0]["bm25_score"] == 12.0
    assert bm25["results"][0]["dense_score"] is None

    hybrid = (
        await api.post(
            f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
            headers=headers,
            json={**base, "strategy": "hybrid_rrf"},
        )
    ).json()
    assert hybrid["diagnostics"]["primary_score_type"] == "rrf_score"
    assert hybrid["results"][0]["rrf_score"] is not None
    assert hybrid["diagnostics"]["score_scales_independent"] is True

    reranked = (
        await api.post(
            f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
            headers=headers,
            json={**base, "strategy": "hybrid_rerank"},
        )
    ).json()
    assert reranked["diagnostics"]["primary_score_type"] == "reranker_score"
    assert reranked["diagnostics"]["reranked"] is True
    assert reranked["results"][0]["reranker_score"] is not None

    # strict isolation filter on every query
    for f in store.dense_filters + store.lexical_filters:
        assert f.scope == "rag_sandbox"
        assert f.experiment_id == exp["id"]
        assert f.owner_id == "curator-1"
        assert f.config_fingerprint == index["index_fingerprint"]
        assert f.sandbox_document_id == doc["id"]

    # no production store use
    assert len(ctx["prod_store"].dense_vectors) == 0
    assert len(ctx["prod_store"].lexical_queries) == 0

    # append-only retrieval runs
    detail = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    retrieval_runs = [r for r in detail["runs"] if r["stage"] == "retrieval"]
    assert len(retrieval_runs) == 4
    assert all(r["status"] == "succeeded" for r in retrieval_runs)


async def test_retrieve_requires_successful_index_and_owner_scope(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc = ctx["headers"], ctx["exp"], ctx["doc"]

    # wrong fingerprint
    bad = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": "index_missing",
            "query": "reference",
            "strategy": "dense",
            "top_k": 3,
        },
    )
    assert bad.status_code == 404

    # cross-owner
    other = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
        headers={"X-User-ID": "admin-1"},
        json={
            "document_id": doc["id"],
            "index_fingerprint": ctx["index"]["index_fingerprint"],
            "query": "reference",
            "strategy": "dense",
            "top_k": 3,
        },
    )
    assert other.status_code == 404


async def test_retrieve_rejects_failed_index_fingerprint(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc = ctx["headers"], ctx["exp"], ctx["doc"]

    # create a failed indexing run for a fake fingerprint by inserting via API path is hard;
    # simulate by creating another experiment where indexing fails.
    # Easier: call retrieve with a fingerprint that only has a failed run record.
    # We'll create a failed run by making embedding fail for a new config.
    from tests.test_rag_sandbox_indexing import FailingEmbedProvider

    monkeypatch.setattr(
        "app.services.providers.get_embedding_provider", lambda: FailingEmbedProvider()
    )
    bad_index = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 300, "overlap_chars": 30}},
    )
    # indexing endpoint returns AppError 500 for unexpected embed failure
    assert bad_index.status_code == 500

    # find failed run fingerprint? response is error; read runs.
    detail = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    failed = [r for r in detail["runs"] if r["stage"] == "indexing" and r["status"] == "failed"][0]
    fp = failed["config_fingerprint"]
    assert fp

    # restore embedder for retrieval
    monkeypatch.setattr(
        "app.services.providers.get_embedding_provider", lambda: FakeEmbeddingProvider()
    )
    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": fp,
            "query": "reference",
            "strategy": "dense",
            "top_k": 3,
        },
    )
    assert resp.status_code == 409
