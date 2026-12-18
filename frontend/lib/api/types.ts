export type ApiErrorBody = {
  error?: {
    code?: string;
    message?: string;
    details?: unknown;
    request_id?: string | null;
  };
};

/* ----------------------------- RAG sandbox ----------------------------- */

export type SandboxStage = "ingestion" | "chunking" | "indexing" | "retrieval" | "validation" | "evaluation";
export type SandboxRunStatus = "running" | "succeeded" | "failed";

export interface RagSandboxRun {
  id: string;
  experiment_id: string;
  stage: SandboxStage;
  status: SandboxRunStatus;
  config_fingerprint: string | null;
  config: Record<string, unknown>;
  input_refs: Record<string, unknown>;
  result_summary: Record<string, unknown>;
  artifact_refs: Record<string, unknown>;
  error_detail: string | null;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  created_at: string;
}

export interface RagSandboxDocument {
  id: string;
  experiment_id: string;
  filename: string;
  content_type: string | null;
  size_bytes: number;
  sha256: string;
  source: string;
  source_type: string;
  title: string;
  domain: string;
  document_type: string;
  language: string;
  jurisdiction: string | null;
  extraction_status: string;
  page_count: number | null;
  extracted_char_count: number;
  normalized_excerpt: string | null;
  error_detail: string | null;
  document_metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface RagSandboxExperimentSummary {
  id: string;
  name: string;
  description: string | null;
  deleted_at?: string | null;
  deletion_status?: string;
  created_at: string;
  updated_at: string;
  document_count: number;
  run_count: number;
}

export interface RagSandboxExperiment {
  id: string;
  name: string;
  description: string | null;
  deleted_at?: string | null;
  deletion_status?: string;
  created_at: string;
  updated_at: string;
  documents: RagSandboxDocument[];
  runs: RagSandboxRun[];
}

export interface RagSandboxExperimentCreate {
  name: string;
  description?: string | null;
}

export interface RagSandboxChunkConfig {
  max_chars: number;
  overlap_chars: number;
}

export interface RagSandboxChunkPreviewRequest {
  document_id: string;
  chunk_config: RagSandboxChunkConfig;
}

export interface RagSandboxChunkPreviewItem {
  chunk_index: number;
  section: string;
  text: string;
  char_count: number;
  content_sha256: string;
  embedding_text_preview: string;
  preview_chunk_id: string;
}

export interface RagSandboxChunkPreviewResponse {
  experiment_id: string;
  document_id: string;
  run_id: string;
  chunk_fingerprint: string;
  config: Record<string, unknown>;
  fixed_behaviors: Record<string, unknown>;
  chunk_count: number;
  chunks: RagSandboxChunkPreviewItem[];
}

export interface RagSandboxIndexRequest {
  document_id: string;
  chunk_config: RagSandboxChunkConfig;
  embedding_model?: string;
}

export interface RagSandboxIndexResponse {
  experiment_id: string;
  document_id: string;
  run_id: string;
  chunk_fingerprint: string;
  index_fingerprint: string;
  embedding_model: string;
  embedding_dimensions: number;
  dense_vector_name: string;
  sparse_vector_name: string;
  bm25_model: string;
  collection: string;
  chunk_count: number;
  indexed_point_count: number;
  failed_point_count: number;
  duration_ms: number;
  idempotent_upsert: boolean;
  payload_schema: Record<string, unknown>;
  storage?: Record<string, unknown>;
}

export type RagRetrievalStrategy = "dense" | "bm25" | "hybrid_rrf" | "hybrid_rerank";

export interface RagSandboxRetrievalRequest {
  document_id: string;
  index_fingerprint: string;
  query: string;
  strategy: RagRetrievalStrategy;
  top_k: number;
  reranker_model?: string;
}

export interface RagSandboxRetrievedChunk {
  rank: number;
  point_id: string;
  chunk_index: number | null;
  section: string | null;
  text: string;
  source: string | null;
  score_type: string;
  score: number | null;
  dense_score: number | null;
  dense_rank: number | null;
  bm25_score: number | null;
  bm25_rank: number | null;
  rrf_score: number | null;
  reranker_score: number | null;
}

export interface RagSandboxRetrievalResponse {
  experiment_id: string;
  document_id: string;
  run_id: string;
  index_fingerprint: string;
  strategy: string;
  query: string;
  top_k: number;
  results: RagSandboxRetrievedChunk[];
  diagnostics: Record<string, unknown>;
}

export interface RagSandboxCompareRetrievalRequest {
  document_id: string;
  index_fingerprint: string;
  query: string;
  top_k: number;
  include_rerank: boolean;
  reranker_model?: string;
}

export interface RagSandboxCompareRetrievalResponse {
  experiment_id: string;
  document_id: string;
  index_fingerprint: string;
  query: string;
  top_k: number;
  runs: Record<string, RagSandboxRetrievalResponse>;
}

export interface RagSandboxCapabilities {
  embedding_models: string[];
  default_embedding_model: string;
  reranker_models: string[];
  default_reranker_model: string;
  retrieval_strategies: RagRetrievalStrategy[];
  chunk_defaults: RagSandboxChunkConfig;
  limits: Record<string, number>;
  storage: { qdrant_collection: string; qdrant_url_configured: boolean; qdrant_dashboard_url: string | null };
}

export interface RagSandboxValidationRequest {
  document_id: string;
  index_fingerprint: string;
  retrieval_run_id?: string;
  point_ids?: string[];
}

export interface RagSandboxChunkValidationResult {
  point_id: string;
  chunk_id_present: boolean;
  belongs_to_experiment: boolean;
  belongs_to_owner: boolean;
  belongs_to_document: boolean;
  index_fingerprint_match: boolean;
  source_present: boolean;
  source_matches_document: boolean;
  provenance_present: boolean;
  jurisdiction_applicable: "applicable" | "not_applicable" | "unresolved";
  effective_date_applicable: "applicable" | "not_applicable" | "unresolved";
  deterministic_pass: boolean;
  semantic_support_status: "review_required" | "model_dependent_unavailable";
  notes: string[];
}

export interface RagSandboxValidationResponse {
  experiment_id: string;
  document_id: string;
  run_id: string;
  index_fingerprint: string;
  retrieval_run_id: string | null;
  chunk_count: number;
  passed_count: number;
  failed_count: number;
  results: RagSandboxChunkValidationResult[];
  summary: Record<string, unknown>;
}

export interface RagSandboxEvalQuery {
  query_id: string;
  query: string;
  relevant_point_ids?: string[];
  relevant_chunk_indexes?: number[];
}

export interface RagSandboxEvaluationRequest {
  document_id: string;
  index_fingerprint: string;
  strategy: RagRetrievalStrategy;
  top_k: number;
  dataset_name: string;
  queries: RagSandboxEvalQuery[];
}

export interface RagSandboxEvaluationResponse {
  experiment_id: string;
  document_id: string;
  run_id: string;
  index_fingerprint: string;
  strategy: string;
  top_k: number;
  dataset_name: string;
  dataset_hash: string;
  metrics: Record<string, unknown>;
  per_query: Array<Record<string, unknown>>;
  diagnostics: Record<string, unknown>;
}
