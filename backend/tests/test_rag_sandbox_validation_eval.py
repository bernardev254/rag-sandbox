from __future__ import annotations

import io

import pytest

from tests.rag_helpers import FakeEmbeddingProvider, FakeRerankerProvider, FakeVectorStore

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

    resp = await api.post("/api/v1/sandbox/rag/experiments", headers=headers, json={"name": "V"})
    exp = resp.json()
    content = (
        b"# Reference\n\nA document may describe a topic in a file. "
        + (b"Details. " * 30)
        + b"\n\n"
        b"## Alpha\n\nThe first section explains a process within thirty days. "
        + (b"Timeline. " * 30)
        + b"\n\n"
        b"## Beta\n\nThe second section explains a reasonable process. " + (b"Evidence. " * 30)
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
        json={
            "document_id": doc["id"],
            "chunk_config": {"max_chars": 220, "overlap_chars": 20},
        },
    )
    assert idx.status_code == 200, idx.text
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


async def test_validate_retrieval_deterministic_and_scoped(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc, index = ctx["headers"], ctx["exp"], ctx["doc"], ctx["index"]
    store = ctx["sandbox_store"]

    # retrieve to get real point ids
    # seed deterministic lexical/dense hits matching indexed points
    point_ids = list(store.points.keys())[:2]
    store.dense_hits = [
        type("H", (), {"id": pid, "score": 1.0, "payload": dict(store.points[pid].payload)})()
        for pid in point_ids
    ]
    store.lexical_hits = []

    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/validate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "point_ids": point_ids,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["chunk_count"] == 2
    assert body["passed_count"] == 2
    assert body["failed_count"] == 0
    assert body["summary"]["semantic_support_status"] == "review_required"
    for r in body["results"]:
        assert r["belongs_to_experiment"] is True
        assert r["belongs_to_owner"] is True
        assert r["belongs_to_document"] is True
        assert r["index_fingerprint_match"] is True
        assert r["source_present"] is True
        assert r["source_matches_document"] is True
        assert r["provenance_present"] is True
        assert r["deterministic_pass"] is True
        assert r["semantic_support_status"] == "review_required"

    # wrong index fingerprint
    bad = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/validate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": "f" * 64,
            "point_ids": point_ids,
        },
    )
    assert bad.status_code == 404

    # point from other experiment/owner not present
    missing = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/validate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "point_ids": ["not-a-real-point"],
        },
    )
    assert missing.status_code == 200
    mbody = missing.json()
    assert mbody["failed_count"] == 1
    assert mbody["results"][0]["deterministic_pass"] is False
    assert mbody["results"][0]["chunk_id_present"] is False


async def test_validate_from_retrieval_run_and_owner_scope(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc, index = ctx["headers"], ctx["exp"], ctx["doc"], ctx["index"]
    store = ctx["sandbox_store"]
    point_ids = list(store.points.keys())[:2]
    store.dense_hits = [store.points[pid] for pid in point_ids]
    store.lexical_hits = []
    # make search_dense/lexical return SearchHit-like objects
    from app.services.interfaces import SearchHit

    store.dense_hits = [
        SearchHit(id=pid, score=0.9 - i * 0.1, payload=dict(store.points[pid].payload))
        for i, pid in enumerate(point_ids)
    ]
    store.lexical_hits = []

    retr = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/retrieve",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "query": "process investigation",
            "strategy": "dense",
            "top_k": 2,
        },
    )
    assert retr.status_code == 200, retr.text
    run_id = retr.json()["run_id"]

    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/validate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "retrieval_run_id": run_id,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["retrieval_run_id"] == run_id
    assert body["chunk_count"] >= 1
    assert body["passed_count"] == body["chunk_count"]

    # owner isolation (different user/owner cannot access another owner's experiment)
    other = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/validate",
        headers={"X-User-ID": "curator-2"},
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "point_ids": point_ids,
        },
    )
    assert other.status_code in {403, 404}


async def test_evaluate_uses_supplied_labels_and_records_run(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc, index = ctx["headers"], ctx["exp"], ctx["doc"], ctx["index"]
    store = ctx["sandbox_store"]
    from app.services.interfaces import SearchHit

    point_ids = list(store.points.keys())
    assert len(point_ids) >= 2
    relevant = point_ids[0]
    irrelevant = point_ids[1] if len(point_ids) > 1 else point_ids[0]
    store.dense_hits = [
        SearchHit(id=relevant, score=0.9, payload=dict(store.points[relevant].payload)),
        SearchHit(id=irrelevant, score=0.1, payload=dict(store.points[irrelevant].payload)),
    ]
    store.lexical_hits = []

    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/evaluate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": index["index_fingerprint"],
            "strategy": "dense",
            "top_k": 2,
            "dataset_name": "smoke",
            "queries": [
                {
                    "query_id": "q1",
                    "query": "describe a topic",
                    "relevant_point_ids": [relevant],
                },
                {
                    "query_id": "q2",
                    "query": "furnisher investigation",
                    "relevant_point_ids": ["nonexistent"],
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["dataset_name"] == "smoke"
    assert body["dataset_hash"]
    assert body["metrics"]["recall_at_5"] == 0.5
    assert body["metrics"]["precision_at_5"] == 0.1
    assert body["metrics"]["mrr"] == 0.5
    assert body["diagnostics"]["ground_truth_supplied"] is True
    assert body["diagnostics"]["synthetic_labels_generated"] is False
    assert body["diagnostics"]["query_count"] == 2
    assert len(body["per_query"]) == 2
    assert body["per_query"][0]["relevant_ranks"] == [1]
    assert body["per_query"][1]["relevant_ranks"] == []

    # persisted run
    runs = await api.get(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}",
        headers=headers,
    )
    assert runs.status_code == 200
    stages = [r["stage"] for r in runs.json()["runs"]]
    assert "evaluation" in stages


async def test_evaluate_rejects_unknown_index_and_owner_scope(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp, doc = ctx["headers"], ctx["exp"], ctx["doc"]

    bad = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/evaluate",
        headers=headers,
        json={
            "document_id": doc["id"],
            "index_fingerprint": "f" * 64,
            "strategy": "dense",
            "top_k": 2,
            "queries": [{"query_id": "q1", "query": "x", "relevant_point_ids": ["missing"]}],
        },
    )
    assert bad.status_code == 404

    other = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/evaluate",
        headers={"X-User-ID": "curator-2"},
        json={
            "document_id": doc["id"],
            "index_fingerprint": ctx["index"]["index_fingerprint"],
            "strategy": "dense",
            "top_k": 2,
            "queries": [{"query_id": "q1", "query": "x", "relevant_point_ids": ["missing"]}],
        },
    )
    assert other.status_code in {403, 404}
