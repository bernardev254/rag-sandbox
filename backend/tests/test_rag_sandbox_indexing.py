from __future__ import annotations

import io

import pytest

from tests.rag_helpers import FakeEmbeddingProvider, FakeVectorStore

pytestmark = pytest.mark.asyncio


class FailingEmbedProvider(FakeEmbeddingProvider):
    async def embed_documents(self, texts):
        raise RuntimeError("boom-embed")


async def _enable_roles(monkeypatch):
    monkeypatch.setenv("DEV_ADMIN_USER_IDS", "admin-1")
    monkeypatch.setenv("DEV_CURATOR_USER_IDS", "curator-1")
    monkeypatch.setenv("DEV_AUDITOR_USER_IDS", "auditor-1")
    from app.core.config import reset_settings

    reset_settings()


async def _create_experiment_with_doc(api, headers):
    resp = await api.post(
        "/api/v1/sandbox/rag/experiments",
        headers=headers,
        json={"name": "Index exp"},
    )
    assert resp.status_code == 201
    exp = resp.json()
    content = (
        b"# Reference\n\nA document may describe a topic.\n\n## 611\n\nThe CRA must investigate."
    )
    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/documents",
        headers=headers,
        files={"file": ("fcra.md", io.BytesIO(content), "text/markdown")},
        data={"source": "fcra.md", "jurisdiction": "US"},
    )
    assert resp.status_code == 201
    return exp, resp.json()


def _install_sandbox_fakes(monkeypatch, *, embedder=None, sandbox_store=None, prod_store=None):
    embedder = embedder or FakeEmbeddingProvider()
    sandbox_store = sandbox_store or FakeVectorStore()
    prod_store = prod_store or FakeVectorStore()

    monkeypatch.setattr("app.services.providers.get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(
        "app.sandbox_rag.service.get_sandbox_vector_store", lambda settings=None: sandbox_store
    )
    # production store should never be used by sandbox indexing path
    monkeypatch.setattr("app.services.providers.get_vector_store", lambda: prod_store)
    return embedder, sandbox_store, prod_store


async def test_sandbox_index_uses_sandbox_store_and_records_run(api, monkeypatch):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": "curator-1"}
    embedder, sandbox_store, prod_store = _install_sandbox_fakes(monkeypatch)
    exp, doc = await _create_experiment_with_doc(api, headers)

    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["chunk_fingerprint"].startswith("chunk_")
    assert body["index_fingerprint"].startswith("index_")
    assert body["embedding_model"] == embedder.model
    assert body["embedding_dimensions"] == 4
    assert body["chunk_count"] == body["indexed_point_count"] > 0
    assert body["failed_point_count"] == 0

    # only sandbox store used
    assert len(sandbox_store.points) == body["indexed_point_count"]
    assert len(prod_store.points) == 0
    assert prod_store.collection_sizes == []
    assert sandbox_store.collection_sizes == [4]

    sample = next(iter(sandbox_store.points.values()))
    payload = sample.payload
    assert payload["scope"] == "rag_sandbox"
    assert payload["experiment_id"] == exp["id"]
    assert payload["sandbox_document_id"] == doc["id"]
    assert payload["config_fingerprint"] == body["index_fingerprint"]
    assert payload["category"] == "sandbox_knowledge"
    assert payload["lifecycle_status"] == "sandbox_indexed"
    assert payload["retrieval_eligible"] is False
    assert payload["embedding_model"] == embedder.model
    assert payload["embedding_dimensions"] == 4

    # append-only run record
    detail = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    index_runs = [r for r in detail["runs"] if r["stage"] == "indexing"]
    assert len(index_runs) == 1
    assert index_runs[0]["status"] == "succeeded"
    assert index_runs[0]["config_fingerprint"] == body["index_fingerprint"]
    assert index_runs[0]["result_summary"]["indexed_point_count"] == body["indexed_point_count"]


async def test_sandbox_index_is_idempotent_for_same_config(api, monkeypatch):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": "curator-1"}
    _embedder, sandbox_store, _prod = _install_sandbox_fakes(monkeypatch)
    exp, doc = await _create_experiment_with_doc(api, headers)
    req = {"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}}

    r1 = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index", headers=headers, json=req
    )
    r2 = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index", headers=headers, json=req
    )
    assert r1.status_code == 200 and r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1["index_fingerprint"] == b2["index_fingerprint"]
    assert b1["indexed_point_count"] == b2["indexed_point_count"]

    # same point IDs upserted, no duplicates
    ids = list(sandbox_store.points.keys())
    assert len(ids) == len(set(ids)) == b1["indexed_point_count"]

    detail = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    index_runs = [r for r in detail["runs"] if r["stage"] == "indexing"]
    assert len(index_runs) == 2  # append-only
    assert all(r["status"] == "succeeded" for r in index_runs)


async def test_sandbox_index_changed_config_creates_distinct_fingerprint_and_points(
    api, monkeypatch
):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": "curator-1"}
    _embedder, sandbox_store, _prod = _install_sandbox_fakes(monkeypatch)
    exp, doc = await _create_experiment_with_doc(api, headers)

    r1 = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}},
    )
    r2 = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 300, "overlap_chars": 30}},
    )
    b1, b2 = r1.json(), r2.json()
    assert b1["index_fingerprint"] != b2["index_fingerprint"]
    ids1 = {
        pid
        for pid, p in sandbox_store.points.items()
        if p.payload["config_fingerprint"] == b1["index_fingerprint"]
    }
    ids2 = {
        pid
        for pid, p in sandbox_store.points.items()
        if p.payload["config_fingerprint"] == b2["index_fingerprint"]
    }
    assert ids1
    assert ids2
    assert ids1.isdisjoint(ids2)  # old config retained


async def test_sandbox_index_failure_records_run_and_preserves_previous_success(api, monkeypatch):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": "curator-1"}
    embedder = FakeEmbeddingProvider()
    sandbox_store = FakeVectorStore()
    prod_store = FakeVectorStore()
    monkeypatch.setattr("app.services.providers.get_embedding_provider", lambda: embedder)
    monkeypatch.setattr(
        "app.sandbox_rag.service.get_sandbox_vector_store", lambda settings=None: sandbox_store
    )
    monkeypatch.setattr("app.services.providers.get_vector_store", lambda: prod_store)
    exp, doc = await _create_experiment_with_doc(api, headers)
    req = {"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}}

    ok = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index", headers=headers, json=req
    )
    assert ok.status_code == 200
    before_ids = set(sandbox_store.points.keys())
    before_count = len(before_ids)

    # force failure on next attempt
    monkeypatch.setattr(
        "app.services.providers.get_embedding_provider", lambda: FailingEmbedProvider()
    )
    bad = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index", headers=headers, json=req
    )
    assert bad.status_code == 500

    assert set(sandbox_store.points.keys()) == before_ids
    assert len(sandbox_store.points) == before_count

    detail = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    index_runs = [r for r in detail["runs"] if r["stage"] == "indexing"]
    assert len(index_runs) == 2
    assert index_runs[0]["status"] == "failed"
    assert "boom-embed" in (index_runs[0]["error_detail"] or "")
    assert index_runs[1]["status"] == "succeeded"


async def test_sandbox_index_rejects_cross_owner(api, monkeypatch):
    await _enable_roles(monkeypatch)
    _embedder, sandbox_store, prod_store = _install_sandbox_fakes(monkeypatch)
    exp, doc = await _create_experiment_with_doc(api, {"X-User-ID": "curator-1"})

    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/index",
        headers={"X-User-ID": "admin-1"},
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}},
    )
    assert resp.status_code == 404
    assert len(sandbox_store.points) == 0
    assert len(prod_store.points) == 0


async def test_sandbox_qdrant_factory_uses_independent_collection(monkeypatch):
    from app.core.config import reset_settings
    from app.services.sandbox_qdrant import get_sandbox_vector_store

    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.setenv("QDRANT_COLLECTION", "rag_sandbox")
    reset_settings()
    store = get_sandbox_vector_store()
    assert store.collection == "rag_sandbox"
