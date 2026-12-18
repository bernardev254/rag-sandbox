from __future__ import annotations

import io

import pytest

pytestmark = pytest.mark.asyncio


async def _enable_roles(monkeypatch):
    monkeypatch.setenv("DEV_ADMIN_USER_IDS", "admin-1")
    monkeypatch.setenv("DEV_CURATOR_USER_IDS", "curator-1")
    monkeypatch.setenv("DEV_AUDITOR_USER_IDS", "auditor-1")
    from app.core.config import reset_settings

    reset_settings()


async def test_sandbox_experiment_requires_role(api):
    resp = await api.get("/api/v1/sandbox/rag/experiments", headers={"X-User-ID": "random"})
    assert resp.status_code == 403


async def test_sandbox_experiment_document_upload_and_chunk_preview(api, monkeypatch):
    await _enable_roles(monkeypatch)
    headers = {"X-User-ID": "curator-1"}

    # create experiment
    resp = await api.post(
        "/api/v1/sandbox/rag/experiments",
        headers=headers,
        json={"name": "Exp 1", "description": "demo"},
    )
    assert resp.status_code == 201
    exp = resp.json()
    assert exp["name"] == "Exp 1"
    assert exp["documents"] == []

    # upload markdown document
    content = (
        b"# Reference\n\nA document may describe a topic.\n\n"
        b"## Section 611\n\nThe CRA must investigate."
    )
    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/documents",
        headers=headers,
        files={"file": ("fcra.md", io.BytesIO(content), "text/markdown")},
        data={"source": "fcra.md", "jurisdiction": "US"},
    )
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["extraction_status"] == "extracted"
    assert doc["sha256"]
    assert doc["extracted_char_count"] > 0
    assert doc["normalized_excerpt"]
    assert "storage_key" not in doc  # private storage key not exposed

    # list/get show append-only ingestion run
    resp = await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    assert resp.status_code == 200
    detail = resp.json()
    assert len(detail["documents"]) == 1
    assert len(detail["runs"]) == 1
    assert detail["runs"][0]["stage"] == "ingestion"
    assert detail["runs"][0]["status"] == "succeeded"

    # chunk preview (no indexing side effect)
    resp = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/chunk-preview",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 220, "overlap_chars": 20}},
    )
    assert resp.status_code == 200
    preview = resp.json()
    assert preview["chunk_fingerprint"].startswith("chunk_")
    assert preview["chunk_count"] == len(preview["chunks"])
    assert preview["chunk_count"] >= 1
    first = preview["chunks"][0]
    assert first["chunk_index"] == 0
    assert first["char_count"] == len(first["text"])
    assert first["content_sha256"]
    assert first["preview_chunk_id"]
    assert "point_id" not in first  # no actual indexed point id in preview

    # second preview creates distinct run record (append-only)
    resp2 = await api.post(
        f"/api/v1/sandbox/rag/experiments/{exp['id']}/chunk-preview",
        headers=headers,
        json={"document_id": doc["id"], "chunk_config": {"max_chars": 200, "overlap_chars": 20}},
    )
    assert resp2.status_code == 200
    preview2 = resp2.json()
    assert preview2["chunk_fingerprint"] != preview["chunk_fingerprint"]

    resp = await api.get(f"/api/v1/sandbox/rag/experiments/{exp['id']}", headers=headers)
    runs = resp.json()["runs"]
    assert len(runs) == 3  # 1 ingestion + 2 previews
    assert [r["stage"] for r in runs[:2]] == ["chunking", "chunking"]


async def test_sandbox_experiment_is_owner_scoped(api, monkeypatch):
    await _enable_roles(monkeypatch)
    owner_headers = {"X-User-ID": "curator-1"}
    other_headers = {"X-User-ID": "admin-1"}  # different owner

    resp = await api.post(
        "/api/v1/sandbox/rag/experiments",
        headers=owner_headers,
        json={"name": "private"},
    )
    exp_id = resp.json()["id"]

    resp = await api.get(f"/api/v1/sandbox/rag/experiments/{exp_id}", headers=other_headers)
    assert resp.status_code == 404
