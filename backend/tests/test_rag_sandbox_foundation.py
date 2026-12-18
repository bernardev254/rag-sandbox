from __future__ import annotations

import uuid

import pytest

from app.core.config import Settings
from app.rag.sandbox_fingerprints import (
    CHUNKER_VERSION,
    chunk_fingerprint,
    evaluation_fingerprint,
    index_fingerprint,
    retrieval_fingerprint,
    sandbox_point_id,
)
from app.sandbox_rag.schemas import RagSandboxChunkConfig


def test_sandbox_collection_name_is_independent_and_required():
    settings = Settings(qdrant_collection="rag_sandbox")
    assert settings.qdrant_collection_name == "rag_sandbox"

    bad = Settings(qdrant_collection="")
    with pytest.raises(Exception) as exc:
        _ = bad.qdrant_collection_name
    assert "required" in str(exc.value)


def test_stage_fingerprints_are_deterministic_and_stage_specific():
    chunk_a = chunk_fingerprint(document_sha256="abc", max_chars=1200, overlap_chars=180)
    chunk_b = chunk_fingerprint(document_sha256="abc", max_chars=1200, overlap_chars=180)
    chunk_c = chunk_fingerprint(document_sha256="abc", max_chars=900, overlap_chars=180)
    assert chunk_a == chunk_b
    assert chunk_a != chunk_c

    idx_a = index_fingerprint(
        chunk_fingerprint=chunk_a,
        embedding_model="jina-embeddings-v3",
        dense_vector_name="dense",
        sparse_vector_name="bm25",
        bm25_model="qdrant/bm25",
    )
    idx_b = index_fingerprint(
        chunk_fingerprint=chunk_a,
        embedding_model="other-model",
        dense_vector_name="dense",
        sparse_vector_name="bm25",
        bm25_model="qdrant/bm25",
    )
    assert idx_a != idx_b

    ret_a = retrieval_fingerprint(
        index_fingerprint=idx_a,
        strategy="hybrid_rrf",
        filters={"jurisdiction": "US"},
        top_k=8,
        rerank_enabled=False,
        reranker_model=None,
        candidate_limits={"dense": 20, "lexical": 20},
    )
    ret_b = retrieval_fingerprint(
        index_fingerprint=idx_a,
        strategy="dense",
        filters={"jurisdiction": "US"},
        top_k=8,
        rerank_enabled=False,
        reranker_model=None,
        candidate_limits={"dense": 20, "lexical": 20},
    )
    assert ret_a != ret_b

    ev_a = evaluation_fingerprint(
        retrieval_fingerprint=ret_a,
        dataset_sha256="ds1",
        metric_config={"ks": [5, 10]},
    )
    ev_b = evaluation_fingerprint(
        retrieval_fingerprint=ret_a,
        dataset_sha256="ds2",
        metric_config={"ks": [5, 10]},
    )
    assert ev_a != ev_b
    assert chunk_a.startswith("chunk_")
    assert CHUNKER_VERSION


def test_sandbox_point_ids_are_deterministic_and_not_index_only():
    exp = uuid.uuid4()
    doc = uuid.uuid4()
    fp = "index_abc"
    a = sandbox_point_id(
        experiment_id=exp,
        sandbox_document_id=doc,
        index_fingerprint=fp,
        chunk_index=0,
        section="A",
        chunk_text="same text",
    )
    b = sandbox_point_id(
        experiment_id=exp,
        sandbox_document_id=doc,
        index_fingerprint=fp,
        chunk_index=0,
        section="A",
        chunk_text="same text",
    )
    c = sandbox_point_id(
        experiment_id=exp,
        sandbox_document_id=doc,
        index_fingerprint="index_other",
        chunk_index=0,
        section="A",
        chunk_text="same text",
    )
    d = sandbox_point_id(
        experiment_id=exp,
        sandbox_document_id=uuid.uuid4(),
        index_fingerprint=fp,
        chunk_index=0,
        section="A",
        chunk_text="same text",
    )
    assert a == b
    assert a != c
    assert a != d


def test_chunk_config_rejects_overlap_gte_max_chars():
    with pytest.raises(ValueError):
        RagSandboxChunkConfig(max_chars=500, overlap_chars=500)
