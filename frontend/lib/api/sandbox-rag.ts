import { apiRequest } from "./client";
import type {
  RagSandboxCapabilities,
  RagSandboxChunkPreviewRequest,
  RagSandboxChunkPreviewResponse,
  RagSandboxCompareRetrievalRequest,
  RagSandboxCompareRetrievalResponse,
  RagSandboxDocument,
  RagSandboxEvaluationRequest,
  RagSandboxEvaluationResponse,
  RagSandboxExperiment,
  RagSandboxExperimentCreate,
  RagSandboxExperimentSummary,
  RagSandboxIndexRequest,
  RagSandboxIndexResponse,
  RagSandboxRetrievalRequest,
  RagSandboxRetrievalResponse,
  RagSandboxValidationRequest,
  RagSandboxValidationResponse,
} from "./types";

const BASE = "/api/v1/sandbox/rag/experiments";

export function listSandboxExperiments(userId?: string): Promise<RagSandboxExperimentSummary[]> {
  return apiRequest<RagSandboxExperimentSummary[]>(BASE, { userId });
}

export function getSandboxCapabilities(userId?: string): Promise<RagSandboxCapabilities> {
  return apiRequest<RagSandboxCapabilities>("/api/v1/sandbox/rag/capabilities", { userId });
}

export function createSandboxExperiment(
  body: RagSandboxExperimentCreate,
  userId?: string,
): Promise<RagSandboxExperiment> {
  return apiRequest<RagSandboxExperiment>(BASE, { method: "POST", body, userId });
}

export function getSandboxExperiment(experimentId: string, userId?: string): Promise<RagSandboxExperiment> {
  return apiRequest<RagSandboxExperiment>(`${BASE}/${encodeURIComponent(experimentId)}`, { userId });
}

export function uploadSandboxDocument(
  experimentId: string,
  body: {
    file: File;
    source?: string;
    domain?: string;
    document_type?: string;
    jurisdiction?: string;
    language?: string;
  },
  userId?: string,
): Promise<RagSandboxDocument> {
  const form = new FormData();
  form.append("file", body.file);
  if (body.source?.trim()) form.append("source", body.source.trim());
  if (body.domain?.trim()) form.append("domain", body.domain.trim());
  if (body.document_type?.trim()) form.append("document_type", body.document_type.trim());
  if (body.jurisdiction?.trim()) form.append("jurisdiction", body.jurisdiction.trim());
  if (body.language?.trim()) form.append("language", body.language.trim());
  return apiRequest<RagSandboxDocument>(`${BASE}/${encodeURIComponent(experimentId)}/documents`, {
    method: "POST",
    body: form,
    userId,
  });
}

export function previewSandboxChunks(
  experimentId: string,
  body: RagSandboxChunkPreviewRequest,
  userId?: string,
): Promise<RagSandboxChunkPreviewResponse> {
  return apiRequest<RagSandboxChunkPreviewResponse>(
    `${BASE}/${encodeURIComponent(experimentId)}/chunk-preview`,
    { method: "POST", body, userId },
  );
}

export function indexSandboxDocument(
  experimentId: string,
  body: RagSandboxIndexRequest,
  userId?: string,
): Promise<RagSandboxIndexResponse> {
  return apiRequest<RagSandboxIndexResponse>(`${BASE}/${encodeURIComponent(experimentId)}/index`, {
    method: "POST",
    body,
    userId,
  });
}

export function retrieveSandbox(
  experimentId: string,
  body: RagSandboxRetrievalRequest,
  userId?: string,
): Promise<RagSandboxRetrievalResponse> {
  return apiRequest<RagSandboxRetrievalResponse>(`${BASE}/${encodeURIComponent(experimentId)}/retrieve`, {
    method: "POST",
    body,
    userId,
  });
}

export function compareSandboxRetrieval(
  experimentId: string,
  body: RagSandboxCompareRetrievalRequest,
  userId?: string,
): Promise<RagSandboxCompareRetrievalResponse> {
  return apiRequest<RagSandboxCompareRetrievalResponse>(`${BASE}/${encodeURIComponent(experimentId)}/compare-retrieval`, {
    method: "POST",
    body,
    userId,
  });
}

export function validateSandbox(
  experimentId: string,
  body: RagSandboxValidationRequest,
  userId?: string,
): Promise<RagSandboxValidationResponse> {
  return apiRequest<RagSandboxValidationResponse>(`${BASE}/${encodeURIComponent(experimentId)}/validate`, {
    method: "POST",
    body,
    userId,
  });
}

export function evaluateSandbox(
  experimentId: string,
  body: RagSandboxEvaluationRequest,
  userId?: string,
): Promise<RagSandboxEvaluationResponse> {
  return apiRequest<RagSandboxEvaluationResponse>(`${BASE}/${encodeURIComponent(experimentId)}/evaluate`, {
    method: "POST",
    body,
    userId,
  });
}

export function deleteSandboxExperiment(experimentId: string, userId?: string): Promise<{ deleted: boolean; experiment_id: string }> {
  return apiRequest<{ deleted: boolean; experiment_id: string }>(`${BASE}/${encodeURIComponent(experimentId)}`, {
    method: "DELETE",
    userId,
  });
}
