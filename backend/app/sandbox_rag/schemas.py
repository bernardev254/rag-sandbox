"""Schemas for the RAG sandbox experiment APIs."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SandboxStage = Literal[
    "ingestion",
    "chunking",
    "indexing",
    "retrieval",
    "validation",
    "evaluation",
    "deletion",
]
RunStatus = Literal["running", "succeeded", "failed"]


class RagSandboxExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)


class RagSandboxRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    experiment_id: uuid.UUID
    stage: SandboxStage
    status: RunStatus
    config_fingerprint: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    input_refs: dict[str, Any] = Field(default_factory=dict)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: dict[str, Any] = Field(default_factory=dict)
    error_detail: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    created_at: datetime


class RagSandboxDocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    experiment_id: uuid.UUID
    filename: str
    content_type: str | None = None
    size_bytes: int
    sha256: str
    source: str
    source_type: str
    title: str
    domain: str = "general"
    document_type: str = "reference"
    language: str = "en"
    jurisdiction: str | None = None
    extraction_status: str
    page_count: int | None = None
    extracted_char_count: int
    normalized_excerpt: str | None = None
    error_detail: str | None = None
    document_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _populate_domain_metadata(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        metadata = value.get("document_metadata") or {}
        if not isinstance(metadata, dict):
            return value
        value.setdefault("domain", str(metadata.get("domain") or "general"))
        value.setdefault("document_type", str(metadata.get("document_type") or "reference"))
        value.setdefault("language", str(metadata.get("language") or "en"))
        return value


class RagSandboxExperimentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None = None
    deleted_at: datetime | None = None
    deletion_status: str = "active"
    created_at: datetime
    updated_at: datetime
    documents: list[RagSandboxDocumentRead] = Field(default_factory=list)
    runs: list[RagSandboxRunRead] = Field(default_factory=list)


class RagSandboxExperimentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None = None
    deleted_at: datetime | None = None
    deletion_status: str = "active"
    created_at: datetime
    updated_at: datetime
    document_count: int = 0
    run_count: int = 0


class RagSandboxChunkConfig(BaseModel):
    # Only parameters supported by the current chunker are editable.
    max_chars: int = Field(default=1200, ge=200, le=8000)
    overlap_chars: int = Field(default=180, ge=0, le=4000)

    def model_post_init(self, __context: Any) -> None:
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")


class RagSandboxChunkPreviewRequest(BaseModel):
    document_id: uuid.UUID
    chunk_config: RagSandboxChunkConfig = Field(default_factory=RagSandboxChunkConfig)


class RagSandboxChunkPreviewItem(BaseModel):
    chunk_index: int
    section: str
    text: str
    char_count: int
    content_sha256: str
    embedding_text_preview: str
    # Actual indexed point IDs are UUID5(experiment, document, index_fingerprint, chunk identity).
    # Preview has no index fingerprint yet; this ID is a deterministic chunk-preview identity only.
    preview_chunk_id: uuid.UUID


class RagSandboxChunkPreviewResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    run_id: uuid.UUID
    chunk_fingerprint: str
    config: dict[str, Any]
    fixed_behaviors: dict[str, Any]
    chunk_count: int
    chunks: list[RagSandboxChunkPreviewItem]


class RagSandboxIndexRequest(BaseModel):
    document_id: uuid.UUID
    chunk_config: RagSandboxChunkConfig = Field(default_factory=RagSandboxChunkConfig)
    embedding_model: str | None = Field(default=None, max_length=255)


class RagSandboxIndexResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    run_id: uuid.UUID
    chunk_fingerprint: str
    index_fingerprint: str
    embedding_model: str
    embedding_dimensions: int
    dense_vector_name: str
    sparse_vector_name: str
    bm25_model: str
    collection: str
    chunk_count: int
    indexed_point_count: int
    failed_point_count: int
    duration_ms: int
    idempotent_upsert: bool = True
    payload_schema: dict[str, Any] = Field(default_factory=dict)
    storage: dict[str, Any] = Field(default_factory=dict)


class RagSandboxRetrievalRequest(BaseModel):
    document_id: uuid.UUID
    index_fingerprint: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=2000)
    strategy: Literal["dense", "bm25", "hybrid_rrf", "hybrid_rerank"] = "hybrid_rrf"
    top_k: int = Field(default=8, ge=1, le=20)
    reranker_model: str | None = Field(default=None, max_length=255)


class RagSandboxRetrievedChunk(BaseModel):
    rank: int
    point_id: str
    chunk_index: int | None = None
    section: str | None = None
    text: str = ""
    source: str | None = None
    score_type: str
    score: float | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


class RagSandboxRetrievalResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    run_id: uuid.UUID
    index_fingerprint: str
    strategy: str
    query: str
    top_k: int
    results: list[RagSandboxRetrievedChunk]
    diagnostics: dict[str, Any]


class RagSandboxCompareRetrievalRequest(BaseModel):
    document_id: uuid.UUID
    index_fingerprint: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    include_rerank: bool = True
    reranker_model: str | None = Field(default=None, max_length=255)


class RagSandboxCompareRetrievalResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    index_fingerprint: str
    query: str
    top_k: int
    runs: dict[str, RagSandboxRetrievalResponse]


class RagSandboxValidationRequest(BaseModel):
    document_id: uuid.UUID
    index_fingerprint: str = Field(min_length=1, max_length=128)
    retrieval_run_id: uuid.UUID | None = None
    point_ids: list[str] = Field(default_factory=list, max_length=50)

    def model_post_init(self, __context: Any) -> None:
        if not self.retrieval_run_id and not self.point_ids:
            raise ValueError("Provide retrieval_run_id or point_ids")
        if self.retrieval_run_id and self.point_ids:
            raise ValueError("Provide either retrieval_run_id or point_ids, not both")


class RagSandboxChunkValidationResult(BaseModel):
    point_id: str
    chunk_id_present: bool
    belongs_to_experiment: bool
    belongs_to_owner: bool
    belongs_to_document: bool
    index_fingerprint_match: bool
    source_present: bool
    source_matches_document: bool
    provenance_present: bool
    jurisdiction_applicable: Literal["applicable", "not_applicable", "unresolved"]
    effective_date_applicable: Literal["applicable", "not_applicable", "unresolved"]
    deterministic_pass: bool
    semantic_support_status: Literal["review_required", "model_dependent_unavailable"]
    notes: list[str] = Field(default_factory=list)


class RagSandboxValidationResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    run_id: uuid.UUID
    index_fingerprint: str
    retrieval_run_id: uuid.UUID | None = None
    chunk_count: int
    passed_count: int
    failed_count: int
    results: list[RagSandboxChunkValidationResult]
    summary: dict[str, Any]


class RagSandboxEvalQuery(BaseModel):
    query_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=2000)
    relevant_point_ids: list[str] = Field(default_factory=list)
    relevant_chunk_indexes: list[int] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if not self.relevant_point_ids and not self.relevant_chunk_indexes:
            raise ValueError(
                "Each evaluation query needs relevant_point_ids or relevant_chunk_indexes"
            )


class RagSandboxEvaluationRequest(BaseModel):
    document_id: uuid.UUID
    index_fingerprint: str = Field(min_length=1, max_length=128)
    strategy: Literal["dense", "bm25", "hybrid_rrf", "hybrid_rerank"] = "hybrid_rrf"
    top_k: int = Field(default=10, ge=1, le=20)
    dataset_name: str = Field(default="inline", max_length=255)
    queries: list[RagSandboxEvalQuery] = Field(min_length=1, max_length=100)


class RagSandboxEvaluationResponse(BaseModel):
    experiment_id: uuid.UUID
    document_id: uuid.UUID
    run_id: uuid.UUID
    index_fingerprint: str
    strategy: str
    top_k: int
    dataset_name: str
    dataset_hash: str
    metrics: dict[str, Any]
    per_query: list[dict[str, Any]]
    diagnostics: dict[str, Any]
