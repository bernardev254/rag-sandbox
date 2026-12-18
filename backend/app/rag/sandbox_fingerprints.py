"""Deterministic fingerprints and IDs for the RAG sandbox.

Fingerprints are stage-specific and stable for canonicalized inputs:
- chunk: document hash + chunk config + chunker behavior version
- index: chunk fingerprint + embedding model + vector schema
- retrieval: index fingerprint + strategy/filters/reranker config
- evaluation: retrieval fingerprint + dataset hash + metric config

Point IDs are UUID5 values derived from experiment/document/index fingerprint and
chunk identity; chunk index alone is never sufficient.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

CHUNKER_VERSION = "rag_sandbox.chunking.section_aware.v1"
SANDBOX_POINT_NAMESPACE = uuid.UUID("8d4b2a70-2d8b-4b95-a35a-9d5a6a4f010c")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(value: str | bytes) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def _fingerprint(prefix: str, payload: dict[str, Any]) -> str:
    return f"{prefix}_{sha256_hex(canonical_json(payload))}"


def chunk_fingerprint(
    *,
    document_sha256: str,
    max_chars: int,
    overlap_chars: int,
) -> str:
    return _fingerprint(
        "chunk",
        {
            "chunker_version": CHUNKER_VERSION,
            "document_sha256": document_sha256,
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
        },
    )


def index_fingerprint(
    *,
    chunk_fingerprint: str,
    embedding_model: str,
    dense_vector_name: str,
    sparse_vector_name: str,
    bm25_model: str,
) -> str:
    return _fingerprint(
        "index",
        {
            "chunk_fingerprint": chunk_fingerprint,
            "embedding_model": embedding_model,
            "dense_vector_name": dense_vector_name,
            "sparse_vector_name": sparse_vector_name,
            "bm25_model": bm25_model,
        },
    )


def retrieval_fingerprint(
    *,
    index_fingerprint: str,
    strategy: str,
    filters: dict[str, Any] | None,
    top_k: int,
    rerank_enabled: bool,
    reranker_model: str | None,
    candidate_limits: dict[str, int],
) -> str:
    return _fingerprint(
        "retrieval",
        {
            "index_fingerprint": index_fingerprint,
            "strategy": strategy,
            "filters": filters or {},
            "top_k": top_k,
            "rerank_enabled": rerank_enabled,
            "reranker_model": reranker_model,
            "candidate_limits": candidate_limits,
        },
    )


def evaluation_fingerprint(
    *,
    retrieval_fingerprint: str,
    dataset_sha256: str,
    metric_config: dict[str, Any],
) -> str:
    return _fingerprint(
        "evaluation",
        {
            "retrieval_fingerprint": retrieval_fingerprint,
            "dataset_sha256": dataset_sha256,
            "metric_config": metric_config,
        },
    )


def sandbox_point_id(
    *,
    experiment_id: uuid.UUID,
    sandbox_document_id: uuid.UUID,
    index_fingerprint: str,
    chunk_index: int,
    section: str,
    chunk_text: str,
) -> uuid.UUID:
    chunk_digest = sha256_hex(chunk_text)[:16]
    name = "|".join(
        [
            str(experiment_id),
            str(sandbox_document_id),
            index_fingerprint,
            str(chunk_index),
            section[:1024],
            chunk_digest,
        ]
    )
    return uuid.uuid5(SANDBOX_POINT_NAMESPACE, name)
