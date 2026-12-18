from __future__ import annotations

import io

import pytest
from qdrant_client.http import models as qm

from tests.rag_helpers import FakeEmbeddingProvider, FakeRerankerProvider, FakeVectorStore

pytestmark = pytest.mark.asyncio


async def _enable_roles(monkeypatch):
    monkeypatch.setenv("DEV_ADMIN_USER_IDS", "admin-1")
    monkeypatch.setenv("DEV_CURATOR_USER_IDS", "curator-1")
    monkeypatch.setenv("DEV_AUDITOR_USER_IDS", "auditor-1")
    from app.core.config import reset_settings

    reset_settings()


class FakeQdrantClient:
    def __init__(self) -> None:
        self.delete_calls: list[dict] = []
        self.fail_delete = False

    async def delete(self, *, collection_name, points_selector, wait):
        if self.fail_delete:
            raise RuntimeError("qdrant unavailable")
        self.delete_calls.append(
            {"collection_name": collection_name, "points_selector": points_selector, "wait": wait}
        )


class FakeSandboxStore(FakeVectorStore):
    def __init__(self) -> None:
        super().__init__()
        self.collection = "rag_sandbox_chunks"
        self._client = FakeQdrantClient()
        self.client = self._client


async def _create_indexed(api, monkeypatch, *, user="curator-1"):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": user}
    embedder = FakeEmbeddingProvider()
    sandbox_store = FakeSandboxStore()
    prod_store = FakeVectorStore()
    reranker = FakeRerankerProvider()
    monkeypatch.setattr("app.services.providers.get_embedding_provider", lambda: embedder)
    monkeypatch.setattr("app.services.providers.get_reranker_provider", lambda: reranker)
    monkeypatch.setattr(
        "app.sandbox_rag.service.get_sandbox_vector_store", lambda settings=None: sandbox_store
    )
    monkeypatch.setattr("app.services.providers.get_vector_store", lambda: prod_store)

    resp = await api.post(
        "/api/v1/sandbox/rag/experiments", headers=headers, json={"name": "Cleanup"}
    )
    exp = resp.json()
    content = b"# Reference\n\nA document may describe a topic. " + (b"Details. " * 30)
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
    assert idx.status_code == 200
    return {
        "headers": headers,
        "exp": exp,
        "doc": doc,
        "index": idx.json(),
        "sandbox_store": sandbox_store,
    }


async def test_soft_delete_hides_experiment_preserves_runs_and_cleans_scoped_resources(
    api, monkeypatch
):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp = ctx["headers"], ctx["exp"]
    store: FakeSandboxStore = ctx["sandbox_store"]

    # sanity: runs exist
    before = (await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)).json()
    assert before["runs"]

    resp = await api.delete(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["deleted"] is True
    assert body["run_history_preserved"] is True
    assert body["vectors_deleted"] is True
    assert body["storage_deleted"] is True

    # qdrant delete scoped to sandbox+owner+experiment only
    assert len(store._client.delete_calls) == 1
    call = store._client.delete_calls[0]
    assert call["collection_name"] == "rag_sandbox_chunks"
    selector = call["points_selector"]
    assert isinstance(selector, qm.FilterSelector)
    must = selector.filter.must
    pairs = {(c.key, c.match.value) for c in must}
    assert ("scope", "rag_sandbox") in pairs
    assert ("owner_id", "curator-1") in pairs
    assert ("experiment_id", exp["id"]) in pairs

    # hidden from ordinary list/get
    listed = await api.get("/api/v1/sandbox/rag/experiments", headers=headers)
    assert listed.status_code == 200
    assert all(item["id"] != exp["id"] for item in listed.json())
    got = await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert got.status_code == 404

    # operations rejected after delete
    upload = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/documents",
        headers=headers,
        files={"file": ("x.md", io.BytesIO(b"# hi\n\ncontent"), "text/markdown")},
        data={"source": "x.md"},
    )
    assert upload.status_code in {404, 409}

    # repeated delete is idempotent
    again = await api.delete(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert again.status_code == 200
    assert again.json()["idempotent"] is True


async def test_delete_rejects_cross_owner_and_keeps_other_experiment(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers = ctx["headers"]
    other = await api.delete(
        f"/api/v1/sandbox/rag/experiments/{ctx['exp']['id']}",
        headers={"X-User-ID": "curator-2"},
    )
    # curator-2 has no role/ownership in this setup? role mapping gives curator role but not owner
    assert other.status_code in {403, 404}

    # original owner can still see it
    got = await api.get(f"/api/v1/sandbox/rag/experiments/{ctx['exp']['id']}", headers=headers)
    assert got.status_code == 200


async def test_delete_failure_is_retryable_and_preserves_history(api, monkeypatch):
    ctx = await _create_indexed(api, monkeypatch)
    headers, exp = ctx["headers"], ctx["exp"]
    store: FakeSandboxStore = ctx["sandbox_store"]
    store._client.fail_delete = True

    resp = await api.delete(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert resp.status_code == 409
    body = resp.json()["error"]["details"]
    assert body["run_history_preserved"] is True
    assert body["vectors_deleted"] is False

    # still hidden/blocked as deleted-pending? get is hidden by deletion_status!=active logic
    listed = await api.get("/api/v1/sandbox/rag/experiments", headers=headers)
    assert all(item["id"] != exp["id"] for item in listed.json())

    # retry succeeds
    store._client.fail_delete = False
    retry = await api.delete(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert retry.status_code == 200
    assert retry.json()["deleted"] is True
