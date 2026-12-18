"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/app-shell";
import { EmptyState, ErrorState, PageLoading } from "@/components/states";
import { Badge } from "@/components/status";
import { isApiError } from "@/lib/api/errors";
import {
  compareSandboxRetrieval,
  createSandboxExperiment,
  deleteSandboxExperiment,
  evaluateSandbox,
  getSandboxCapabilities,
  getSandboxExperiment,
  indexSandboxDocument,
  listSandboxExperiments,
  previewSandboxChunks,
  retrieveSandbox,
  uploadSandboxDocument,
  validateSandbox,
} from "@/lib/api/sandbox-rag";
import type {
  RagSandboxCapabilities,
  RagSandboxChunkConfig,
  RagSandboxChunkPreviewResponse,
  RagSandboxCompareRetrievalResponse,
  RagSandboxEvaluationResponse,
  RagSandboxExperiment,
  RagSandboxExperimentSummary,
  RagSandboxIndexResponse,
  RagSandboxRetrievalResponse,
  RagRetrievalStrategy,
  RagSandboxRun,
  RagSandboxValidationResponse,
} from "@/lib/api/types";
import { formatDate, shortId, sizeLabel } from "@/lib/format";

type Stage = "ingestion" | "chunking" | "indexing" | "retrieval" | "validation" | "evaluation";
const STAGES: Stage[] = ["ingestion", "chunking", "indexing", "retrieval", "validation", "evaluation"];

const DEFAULT_CONFIG: RagSandboxChunkConfig = { max_chars: 1200, overlap_chars: 180 };

function errState(err: unknown): { message: string; code?: string; status?: number } {
  if (isApiError(err)) return { message: err.message, code: err.code, status: err.status };
  return { message: err instanceof Error ? err.message : "Unexpected error." };
}

function runTone(status: string) {
  if (status === "succeeded") return "good" as const;
  if (status === "failed") return "bad" as const;
  if (status === "running") return "warn" as const;
  return "neutral" as const;
}

export default function RagSandboxPage() {
  const [experiments, setExperiments] = useState<RagSandboxExperimentSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [experiment, setExperiment] = useState<RagSandboxExperiment | null>(null);
  const [stage, setStage] = useState<Stage>("ingestion");
  const [loadingList, setLoadingList] = useState(true);
  const [loadingExp, setLoadingExp] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<{ message: string; code?: string; status?: number } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadSource, setUploadSource] = useState("");
  const [uploadJurisdiction, setUploadJurisdiction] = useState("");

  const [docId, setDocId] = useState<string>("");
  const [chunkConfig, setChunkConfig] = useState<RagSandboxChunkConfig>(DEFAULT_CONFIG);
  const [preview, setPreview] = useState<RagSandboxChunkPreviewResponse | null>(null);
  const [indexResult, setIndexResult] = useState<RagSandboxIndexResponse | null>(null);
  const [indexFingerprint, setIndexFingerprint] = useState("");

  const [query, setQuery] = useState("");
  const [strategy, setStrategy] = useState<RagRetrievalStrategy>("hybrid_rrf");
  const [topK, setTopK] = useState(8);
  const [retrieval, setRetrieval] = useState<RagSandboxRetrievalResponse | null>(null);
  const [compare, setCompare] = useState<RagSandboxCompareRetrievalResponse | null>(null);
  const [selectedRetrievalRunId, setSelectedRetrievalRunId] = useState("");
  const [capabilities, setCapabilities] = useState<RagSandboxCapabilities | null>(null);
  const [embeddingModel, setEmbeddingModel] = useState("");
  const [rerankerModel, setRerankerModel] = useState("");

  const [validatePointIds, setValidatePointIds] = useState("");
  const [validateRunId, setValidateRunId] = useState("");
  const [validation, setValidation] = useState<RagSandboxValidationResponse | null>(null);

  const [evalName, setEvalName] = useState("manual-eval");
  const [evalJson, setEvalJson] = useState(
`[
  {
    "query_id": "q1",
    "query": "What does the first section require?",
    "relevant_chunk_indexes": [0]
  }
]`);
  const [evaluation, setEvaluation] = useState<RagSandboxEvaluationResponse | null>(null);

  const loadList = useCallback(async (keepSelection = true) => {
    setLoadingList(true);
    try {
      const [items, caps] = await Promise.all([listSandboxExperiments(), getSandboxCapabilities().catch(() => null)]);
      setExperiments(items);
      if (caps) {
        setCapabilities(caps);
        setEmbeddingModel((prev) => prev || caps.default_embedding_model);
        setRerankerModel((prev) => prev || caps.default_reranker_model);
      }
      if (!keepSelection || !selectedId) {
        if (items[0]) setSelectedId(items[0].id);
      } else if (!items.find((i) => i.id === selectedId) && items[0]) {
        setSelectedId(items[0].id);
      }
      setError(null);
    } catch (err) {
      setError(errState(err));
    } finally {
      setLoadingList(false);
    }
  }, [selectedId]);

  const loadExperiment = useCallback(async (id: string) => {
    if (!id) { setExperiment(null); return; }
    setLoadingExp(true);
    try {
      const exp = await getSandboxExperiment(id);
      setExperiment(exp);
      setDocId((prev) => (prev && exp.documents.some((d) => d.id === prev) ? prev : exp.documents[0]?.id ?? ""));
      // prefill latest successful index fingerprint for selected doc
      const latestIdx = [...exp.runs].reverse().find((r) => r.stage === "indexing" && r.status === "succeeded" && (!docId || r.input_refs.document_id === (exp.documents[0]?.id ?? docId)));
      if (latestIdx && typeof latestIdx.config_fingerprint === "string" && !indexFingerprint) {
        setIndexFingerprint(latestIdx.config_fingerprint);
      }
      setError(null);
    } catch (err) {
      setError(errState(err));
      setExperiment(null);
    } finally {
      setLoadingExp(false);
    }
  }, [docId, indexFingerprint]);

  useEffect(() => { void loadList(false); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (selectedId) void loadExperiment(selectedId); }, [selectedId]); // eslint-disable-line react-hooks/exhaustive-deps

  const selectedDoc = useMemo(() => experiment?.documents.find((d) => d.id === docId) ?? null, [experiment, docId]);
  const successfulIndexRuns = useMemo(
    () => (experiment?.runs ?? []).filter((r) => r.stage === "indexing" && r.status === "succeeded" && r.input_refs.document_id === docId),
    [experiment, docId],
  );
  const latestSuccessfulIndex = [...successfulIndexRuns].reverse()[0] ?? null;
  const availableFingerprints = useMemo(() => {
    const vals = successfulIndexRuns.map((r) => r.config_fingerprint).filter((v): v is string => !!v);
    return [...new Set(vals)];
  }, [successfulIndexRuns]);

  useEffect(() => {
    if (!indexFingerprint && latestSuccessfulIndex?.config_fingerprint) {
      setIndexFingerprint(latestSuccessfulIndex.config_fingerprint);
    }
  }, [latestSuccessfulIndex, indexFingerprint]);

  async function act<T>(name: string, fn: () => Promise<T>, onOk?: (v: T) => void) {
    setBusy(name); setError(null); setNotice(null);
    try {
      const v = await fn();
      onOk?.(v);
      if (selectedId) await loadExperiment(selectedId);
      await loadList(true);
      return v;
    } catch (err) {
      setError(errState(err));
      return undefined;
    } finally {
      setBusy(null);
    }
  }

  const canRun = !busy;
  const disabledReason = !selectedDoc ? "Select a document first." : !canRun ? "An operation is already running." : null;

  return (
    <AppShell>
      <div className="space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">Developer sandbox</p>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight">Interactive RAG Engineering Sandbox</h1>
            <p className="mt-1 max-w-3xl text-sm text-slate-600">
              Inspectable ingestion → chunking → indexing → retrieval → validation → evaluation over the standalone backend’s
              sandbox RAG pipeline. Uses isolated sandbox storage/Qdrant scope; no other application data is mutated.
            </p>
          </div>
          <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <div className="font-semibold">Development identity only</div>
            <div>Dev identity via X-User-ID; roles are assigned server-side from DEV_* IDs. Not production auth.</div>
          </div>
        </div>

        {notice ? <p className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm text-emerald-800">{notice}</p> : null}
        {error ? (
          <ErrorState
            title={error.status === 401 ? "Authentication required" : error.status === 403 ? "Not authorized" : "Request failed"}
            message={error.status === 403 ? "This identity does not have an allowed sandbox role. Configure server-side DEV_* role IDs and use a matching development identity." : error.message}
            code={error.code}
            onRetry={() => { void loadList(); if (selectedId) void loadExperiment(selectedId); }}
          />
        ) : null}

        <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
          <aside className="space-y-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <h2 className="font-semibold">Experiment</h2>
              <div className="mt-3 space-y-2">
                <label className="text-sm block">Select experiment
                  <select value={selectedId} onChange={(e) => { setSelectedId(e.target.value); setPreview(null); setIndexResult(null); setRetrieval(null); setValidation(null); setEvaluation(null); setIndexFingerprint(""); }} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm">
                    <option value="">Select…</option>
                    {experiments.map((e) => <option key={e.id} value={e.id}>{e.name} ({e.document_count} docs)</option>)}
                  </select>
                </label>
                {loadingList ? <p className="text-xs text-slate-500">Loading experiments…</p> : null}
              </div>
              <div className="mt-4 border-t border-slate-100 pt-3 space-y-2">
                <p className="text-sm font-medium">Create experiment</p>
                <input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="Name" className="w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm" />
                <textarea value={newDesc} onChange={(e) => setNewDesc(e.target.value)} placeholder="Description (optional)" className="w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm" rows={2} />
                <button disabled={!canRun || !newName.trim()} onClick={() => void act("create-exp", () => createSandboxExperiment({ name: newName.trim(), description: newDesc.trim() || null }), (exp) => { setNewName(""); setNewDesc(""); setSelectedId(exp.id); setNotice("Experiment created."); })} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Create</button>
              </div>
              {experiment ? (
                <div className="mt-4 border-t border-slate-100 pt-3 space-y-2">
                  <p className="text-xs text-slate-500">ID: <span className="font-mono">{shortId(experiment.id)}</span></p>
                  <p className="text-xs text-slate-500">Updated: {formatDate(experiment.updated_at)}</p>
                  <button disabled={!canRun} onClick={() => { if (!experiment) return; if (!confirm("Soft-delete this experiment? It will be hidden, run history is preserved, and only its sandbox-scoped vectors/artifacts are removed.")) return; void act("delete-exp", () => deleteSandboxExperiment(experiment.id), () => { setExperiment(null); setSelectedId(""); setNotice("Experiment soft-deleted (hidden; run history preserved; sandbox vectors/artifacts cleaned)." ); }); }} className="rounded-md border border-rose-300 px-2 py-1 text-xs font-medium text-rose-700 disabled:opacity-50">Soft-delete experiment</button>
                  <p className="text-[11px] text-slate-500">Removes only this experiment&apos;s sandbox vectors/artifacts and hides it; run history is preserved.</p>
                </div>
              ) : null}
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <h2 className="font-semibold">Documents</h2>
              {!experiment ? <p className="mt-2 text-sm text-slate-500">Select an experiment.</p> : experiment.documents.length === 0 ? <p className="mt-2 text-sm text-slate-500">No documents yet.</p> : (
                <ul className="mt-2 space-y-2">
                  {experiment.documents.map((d) => (
                    <li key={d.id}>
                      <button onClick={() => { setDocId(d.id); setPreview(null); setIndexResult(null); setRetrieval(null); setCompare(null); setValidation(null); setEvaluation(null); setIndexFingerprint(""); setSelectedRetrievalRunId(""); setValidateRunId(""); }} className={`w-full rounded-md border px-2 py-2 text-left text-sm ${docId === d.id ? "border-slate-900 bg-slate-50" : "border-slate-200 hover:bg-slate-50"}`}>
                        <div className="flex items-center justify-between gap-2"><span className="font-medium truncate">{d.filename}</span><Badge toneName={d.extraction_status === "extracted" ? "good" : d.extraction_status === "failed" ? "bad" : "neutral"}>{d.extraction_status}</Badge></div>
                        <div className="mt-1 text-[11px] text-slate-500">{sizeLabel(d.size_bytes)} · {d.extracted_char_count} chars</div>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <h2 className="font-semibold">Pipeline stages</h2>
              <div className="mt-2 space-y-1">
                {STAGES.map((s) => {
                  const count = experiment?.runs.filter((r) => r.stage === s).length ?? 0;
                  const latest = [...(experiment?.runs ?? [])].reverse().find((r) => r.stage === s);
                  return (
                    <button key={s} onClick={() => setStage(s)} className={`flex w-full items-center justify-between rounded-md px-2 py-2 text-sm ${stage === s ? "bg-slate-900 text-white" : "hover:bg-slate-50 text-slate-700"}`}>
                      <span className="capitalize">{s}</span>
                      <span className={`text-xs ${stage === s ? "text-slate-200" : "text-slate-500"}`}>{latest ? latest.status : "no runs"} · {count}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </aside>

          <section className="space-y-4">
            {loadingExp ? <PageLoading label="Loading experiment…" /> : null}
            {!experiment && !loadingExp ? <EmptyState title="No experiment selected" description="Create or select an experiment to start the sandbox workflow." /> : null}

            {experiment && stage === "ingestion" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <div className="flex items-center justify-between gap-3"><div><h2 className="text-lg font-semibold">1. Ingestion</h2><p className="text-sm text-slate-600">Upload a document into private sandbox storage. Extraction runs server-side; no production knowledge write.</p></div></div>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm">File (PDF/MD/TXT/HTML)
                    <input type="file" accept=".pdf,.md,.txt,.html,text/markdown,text/plain,text/html,application/pdf" onChange={(e) => { const f = e.target.files?.[0] ?? null; setUploadFile(f); if (f && !uploadSource) setUploadSource(f.name); }} className="mt-1 block w-full text-sm" />
                  </label>
                  <label className="text-sm">Source
                    <input value={uploadSource} onChange={(e) => setUploadSource(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" placeholder="filename or source id" />
                  </label>
                  <label className="text-sm">Jurisdiction (optional)
                    <input value={uploadJurisdiction} onChange={(e) => setUploadJurisdiction(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" placeholder="e.g. US/Federal" />
                  </label>
                  <div className="text-sm text-slate-600"><div className="font-medium text-slate-800">Constraints (server-enforced)</div><div>Max upload size: 5,000,000 bytes (default). Allowed: PDF, Markdown, TXT, HTML. Private local sandbox storage only.</div></div>
                </div>
                <button disabled={!canRun || !uploadFile} onClick={() => { if (!uploadFile || !experiment) return; void act("upload", () => uploadSandboxDocument(experiment.id, { file: uploadFile, source: uploadSource || uploadFile.name, jurisdiction: uploadJurisdiction || undefined }), (doc) => { setUploadFile(null); setDocId(doc.id); setNotice(`Document ingested (${doc.extraction_status}).`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Upload & extract</button>

                {selectedDoc ? (
                  <div className="rounded-lg border border-slate-200 p-4 text-sm">
                    <div className="flex flex-wrap items-center gap-2"><h3 className="font-semibold">Selected document</h3><Badge toneName={selectedDoc.extraction_status === "extracted" ? "good" : selectedDoc.extraction_status === "failed" ? "bad" : "neutral"}>{selectedDoc.extraction_status}</Badge></div>
                    <dl className="mt-3 grid gap-2 sm:grid-cols-2">
                      <div><dt className="text-slate-500">Filename</dt><dd>{selectedDoc.filename}</dd></div>
                      <div><dt className="text-slate-500">Source / type</dt><dd>{selectedDoc.source} / {selectedDoc.source_type}</dd></div>
                      <div><dt className="text-slate-500">Size / pages</dt><dd>{sizeLabel(selectedDoc.size_bytes)} / {selectedDoc.page_count ?? "—"}</dd></div>
                      <div><dt className="text-slate-500">Extracted chars</dt><dd>{selectedDoc.extracted_char_count}</dd></div>
                      <div className="sm:col-span-2"><dt className="text-slate-500">SHA-256</dt><dd className="font-mono text-xs break-all">{selectedDoc.sha256}</dd></div>
                      <div className="sm:col-span-2"><dt className="text-slate-500">Metadata</dt><dd className="font-mono text-xs break-all">{JSON.stringify(selectedDoc.document_metadata)}</dd></div>
                    </dl>
                    {selectedDoc.normalized_excerpt ? <details className="mt-3"><summary className="cursor-pointer text-sm font-medium">Normalized excerpt</summary><pre className="mt-2 whitespace-pre-wrap rounded bg-slate-50 p-3 text-xs">{selectedDoc.normalized_excerpt}</pre></details> : null}
                    {selectedDoc.error_detail ? <p className="mt-2 text-sm text-rose-700">{selectedDoc.error_detail}</p> : null}
                  </div>
                ) : <p className="text-sm text-slate-500">Select a document to inspect details.</p>}
              </div>
            ) : null}

            {experiment && stage === "chunking" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <h2 className="text-lg font-semibold">2. Chunking</h2>
                <p className="text-sm text-slate-600">Runs deterministic section-aware preview (no indexing). Changing config does not auto-index.</p>
                {!selectedDoc ? <p className="text-sm text-amber-800">Select a document first.</p> : null}
                <div className="grid gap-3 sm:grid-cols-3">
                  <label className="text-sm">max_chars (200-8000)
                    <input type="number" min={200} max={8000} value={chunkConfig.max_chars} onChange={(e) => setChunkConfig((c) => ({ ...c, max_chars: Number(e.target.value) }))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" />
                  </label>
                  <label className="text-sm">overlap_chars (0-4000)
                    <input type="number" min={0} max={4000} value={chunkConfig.overlap_chars} onChange={(e) => setChunkConfig((c) => ({ ...c, overlap_chars: Number(e.target.value) }))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" />
                  </label>
                  <div className="text-sm text-slate-600"><div className="font-medium text-slate-800">Fixed behaviors</div><div>chunker=rag_sandbox.chunking.section_aware.v1; separator priority=paragraph/line/sentence/word/char; headings preserved; no tokenizer/sentence-model controls.</div></div>
                </div>
                <button disabled={!!disabledReason} onClick={() => { if (!experiment || !selectedDoc) return; void act("preview", () => previewSandboxChunks(experiment.id, { document_id: selectedDoc.id, chunk_config: chunkConfig }), (r) => { setPreview(r); setNotice(`Chunk preview ready (${r.chunk_count} chunks).`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Run chunk preview</button>
                {preview ? (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 grid gap-2 sm:grid-cols-2">
                      <div><span className="text-slate-500">chunk_fingerprint:</span> <span className="font-mono break-all">{preview.chunk_fingerprint}</span></div>
                      <div><span className="text-slate-500">chunks:</span> {preview.chunk_count}</div>
                      <div className="sm:col-span-2"><span className="text-slate-500">config:</span> <span className="font-mono break-all">{JSON.stringify(preview.config)}</span></div>
                    </div>
                    <p className="text-xs text-amber-800">Preview IDs are deterministic preview identities, not Qdrant point IDs. Actual indexed point IDs are UUID5(experiment, document, index_fingerprint, chunk identity).</p>
                    <div className="space-y-2 max-h-[60vh] overflow-auto pr-1">
                      {preview.chunks.map((c) => (
                        <details key={c.preview_chunk_id} className="rounded-lg border border-slate-200 p-3">
                          <summary className="cursor-pointer text-sm"><span className="font-medium">#{c.chunk_index}</span> <span className="text-slate-500">· {c.section || "(no section)"} · {c.char_count} chars</span></summary>
                          <div className="mt-2 space-y-2 text-xs">
                            <div><span className="text-slate-500">content_sha256:</span> <span className="font-mono break-all">{c.content_sha256}</span></div>
                            <div><span className="text-slate-500">preview_chunk_id:</span> <span className="font-mono break-all">{c.preview_chunk_id}</span></div>
                            <div><span className="text-slate-500">embedding_text_preview:</span><pre className="mt-1 whitespace-pre-wrap rounded bg-slate-50 p-2">{c.embedding_text_preview}</pre></div>
                            <div><span className="text-slate-500">text:</span><pre className="mt-1 whitespace-pre-wrap rounded bg-white border border-slate-100 p-2">{c.text}</pre></div>
                          </div>
                        </details>
                      ))}
                    </div>
                  </div>
                ) : <p className="text-sm text-slate-500">No preview run yet for this selection.</p>}
              </div>
            ) : null}

            {experiment && stage === "indexing" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <h2 className="text-lg font-semibold">3. Indexing</h2>
                <p className="text-sm text-slate-600">Explicit indexing into isolated sandbox Qdrant collection. Dense + BM25 vectors use deterministic UUID5 point IDs.</p>
                {!selectedDoc ? <p className="text-sm text-amber-800">Select a document first.</p> : null}
                <div className="grid gap-3 sm:grid-cols-3">
                  <label className="text-sm">max_chars<input type="number" min={200} max={8000} value={chunkConfig.max_chars} onChange={(e) => setChunkConfig((c) => ({ ...c, max_chars: Number(e.target.value) }))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" /></label>
                  <label className="text-sm">overlap_chars<input type="number" min={0} max={4000} value={chunkConfig.overlap_chars} onChange={(e) => setChunkConfig((c) => ({ ...c, overlap_chars: Number(e.target.value) }))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" /></label>
                  <div className="text-xs text-slate-600">Server recomputes chunk/index fingerprints; same config is idempotent (safe upsert). Failed/partial run is not a successful index.</div>
                </div>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm">Embedding model
                    <select value={embeddingModel} onChange={(e) => setEmbeddingModel(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5">
                      {(capabilities?.embedding_models ?? [embeddingModel || "jina-embeddings-v3"]).map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </label>
                  <div className="text-xs text-slate-600"><div className="font-medium text-slate-800">Where vectors go</div><div>Collection: <span className="font-mono">{capabilities?.storage.qdrant_collection ?? "rag_sandbox"}</span>. {capabilities?.storage.qdrant_dashboard_url ? <a className="underline" href={capabilities.storage.qdrant_dashboard_url} target="_blank" rel="noreferrer">Open Qdrant dashboard</a> : "Set QDRANT_DASHBOARD_URL for a direct link."}</div></div>
                </div>
                <button disabled={!!disabledReason} onClick={() => { if (!experiment || !selectedDoc) return; void act("index", () => indexSandboxDocument(experiment.id, { document_id: selectedDoc.id, chunk_config: chunkConfig, embedding_model: embeddingModel || undefined }), (r) => { setIndexResult(r); setIndexFingerprint(r.index_fingerprint); setNotice(`Indexed ${r.indexed_point_count}/${r.chunk_count} chunks with ${r.embedding_model}.`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Run indexing</button>
                {indexResult ? (
                  <div className="rounded-lg border border-slate-200 p-4 text-sm grid gap-2 sm:grid-cols-2">
                    <div><span className="text-slate-500">Index fingerprint:</span> <span className="font-mono text-xs break-all">{indexResult.index_fingerprint}</span></div>
                    <div><span className="text-slate-500">Chunk fingerprint:</span> <span className="font-mono text-xs break-all">{indexResult.chunk_fingerprint}</span></div>
                    <div><span className="text-slate-500">Embedding:</span> {indexResult.embedding_model} ({indexResult.embedding_dimensions} dims)</div>
                    <div><span className="text-slate-500">Vectors:</span> dense={indexResult.dense_vector_name} sparse={indexResult.sparse_vector_name}</div>
                    <div><span className="text-slate-500">BM25 model:</span> {indexResult.bm25_model}</div>
                    <div><span className="text-slate-500">Collection:</span> {indexResult.collection}</div>
                    <div><span className="text-slate-500">Chunks / indexed / failed:</span> {indexResult.chunk_count} / {indexResult.indexed_point_count} / {indexResult.failed_point_count}</div>
                    <div><span className="text-slate-500">Duration:</span> {indexResult.duration_ms} ms</div>
                    <div className="sm:col-span-2"><span className="text-slate-500">Storage:</span> <span className="font-mono text-xs break-all">{JSON.stringify(indexResult.storage ?? {})}</span></div>
                    <div className="sm:col-span-2 text-xs text-slate-600">Use the fingerprint in Retrieval/Validation/Evaluation to trace exactly this indexed state.</div>
                  </div>
                ) : null}
                <div className="rounded-lg border border-slate-200 p-4">
                  <h3 className="font-medium">Successful index fingerprints (this document)</h3>
                  {availableFingerprints.length === 0 ? <p className="mt-2 text-sm text-slate-500">No successful index runs for selected document.</p> : (
                    <ul className="mt-2 space-y-1 text-xs font-mono break-all">
                      {availableFingerprints.map((fp) => <li key={fp}><button className={`text-left ${fp===indexFingerprint?"text-slate-900 font-semibold":"text-slate-600 hover:text-slate-900"}`} onClick={() => setIndexFingerprint(fp)}>{fp}</button></li>)}
                    </ul>
                  )}
                </div>
              </div>
            ) : null}

            {experiment && stage === "retrieval" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <h2 className="text-lg font-semibold">4. Retrieval</h2>
                <p className="text-sm text-slate-600">Runs real sandbox retrieval against isolated Qdrant scope. Requires a successful index fingerprint for the selected document.</p>
                {!selectedDoc ? <p className="text-sm text-amber-800">Select a document first.</p> : null}
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm sm:col-span-2">Query<textarea value={query} onChange={(e) => setQuery(e.target.value)} rows={3} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" placeholder="Ask a question about the indexed document..." /></label>
                  <label className="text-sm">Strategy
                    <select value={strategy} onChange={(e) => setStrategy(e.target.value as RagRetrievalStrategy)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5">
                      <option value="dense">Dense</option>
                      <option value="bm25">BM25</option>
                      <option value="hybrid_rrf">Hybrid RRF</option>
                      <option value="hybrid_rerank">Hybrid RRF + reranking</option>
                    </select>
                  </label>
                  <label className="text-sm">Top K (1-20)<input type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" /></label>
                  <label className="text-sm sm:col-span-2">Index fingerprint (successful index required)
                    <input value={indexFingerprint} onChange={(e) => setIndexFingerprint(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" placeholder="Select or paste a successful index fingerprint" list="index-fps" />
                    <datalist id="index-fps">{availableFingerprints.map((fp) => <option key={fp} value={fp} />)}</datalist>
                  </label>
                </div>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm">Reranker model
                    <select value={rerankerModel} onChange={(e) => setRerankerModel(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5">
                      {(capabilities?.reranker_models ?? [rerankerModel || "jina-reranker-v2-base-multilingual"]).map((m) => <option key={m} value={m}>{m}</option>)}
                    </select>
                  </label>
                  <div className="text-xs text-slate-600 self-end">Compare runs dense, BM25, hybrid RRF, and optional reranked hybrid on the same query/fingerprint.</div>
                </div>
                <div className="flex flex-wrap gap-2 items-center">
                  <button disabled={!canRun || !selectedDoc || !query.trim() || !indexFingerprint.trim()} onClick={() => { if (!experiment || !selectedDoc) return; void act("retrieve", () => retrieveSandbox(experiment.id, { document_id: selectedDoc.id, index_fingerprint: indexFingerprint.trim(), query: query.trim(), strategy, top_k: topK, reranker_model: rerankerModel || undefined }), (r) => { setRetrieval(r); setCompare(null); setSelectedRetrievalRunId(r.run_id); setValidateRunId(r.run_id); setNotice(`Retrieval completed (${r.results.length} results, ${r.strategy}, run ${r.run_id.slice(0,8)}).`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Run selected strategy</button>
                  <button disabled={!canRun || !selectedDoc || !query.trim() || !indexFingerprint.trim()} onClick={() => { if (!experiment || !selectedDoc) return; void act("compare", () => compareSandboxRetrieval(experiment.id, { document_id: selectedDoc.id, index_fingerprint: indexFingerprint.trim(), query: query.trim(), top_k: topK, include_rerank: true, reranker_model: rerankerModel || undefined }), (r) => { setCompare(r); const best = r.runs.hybrid_rerank ?? r.runs.hybrid_rrf ?? null; setRetrieval(best); if (best) { setSelectedRetrievalRunId(best.run_id); setValidateRunId(best.run_id); } setNotice(`Compared ${Object.keys(r.runs).length} strategies.`); }); }} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-900 disabled:opacity-50">Compare dense/BM25/hybrid/rerank</button>
                </div>
                {compare ? (
                  <div className="rounded-lg border border-slate-200 p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2"><h3 className="font-medium">Strategy comparison (same query/index)</h3><span className="text-xs text-slate-500">runs: {Object.entries(compare.runs).map(([k,v])=>`${k}=${shortId(v.run_id)}`).join(" · ")}</span></div>
                    <div className="overflow-auto">
                      <table className="min-w-full text-left text-xs">
                        <thead className="text-slate-500 border-b"><tr><th className="py-2 pr-3">strategy</th><th className="py-2 pr-3">run</th><th className="py-2 pr-3">primary score</th><th className="py-2 pr-3">top results (rank · score · chunk)</th></tr></thead>
                        <tbody>
                          {Object.entries(compare.runs).map(([name, run]) => (
                            <tr key={name} className="border-b border-slate-100 align-top">
                              <td className="py-2 pr-3 font-medium">{name}</td>
                              <td className="py-2 pr-3 font-mono">{shortId(run.run_id)}</td>
                              <td className="py-2 pr-3">{String(run.diagnostics.primary_score_type ?? "")}</td>
                              <td className="py-2 pr-3">{run.results.slice(0,5).map((r)=>`#${r.rank} ${r.score ?? "—"} c${r.chunk_index ?? "?"}`).join(" | ")}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <p className="text-xs text-amber-800">Compare by rank/overlap and evidence text, not raw score magnitude across strategies.</p>
                  </div>
                ) : null}
                {retrieval ? (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs grid gap-2 sm:grid-cols-2">
                      <div><span className="text-slate-500">strategy:</span> {retrieval.strategy}</div>
                      <div><span className="text-slate-500">primary score:</span> {String(retrieval.diagnostics.primary_score_type ?? "")}</div>
                      <div><span className="text-slate-500">index fingerprint:</span> <span className="font-mono break-all">{retrieval.index_fingerprint}</span></div>
                      <div><span className="text-slate-500">timing ms:</span> dense={String(retrieval.diagnostics.dense_ms ?? "—")} lexical={String(retrieval.diagnostics.lexical_ms ?? "—")} rerank={String(retrieval.diagnostics.rerank_ms ?? "—")} total={String(retrieval.diagnostics.total_ms ?? "—")}</div>
                      <div><span className="text-slate-500">candidates:</span> dense={String(retrieval.diagnostics.dense_candidates ?? "—")} lexical={String(retrieval.diagnostics.lexical_candidates ?? "—")} fused={String(retrieval.diagnostics.fused_candidates ?? "—")}</div>
                      <div><span className="text-slate-500">reranked:</span> {String(retrieval.diagnostics.reranked ?? false)}</div>
                      <div className="sm:col-span-2"><span className="text-slate-500">isolation filter:</span> <span className="font-mono break-all">{JSON.stringify(retrieval.diagnostics.isolation_filter ?? {})}</span></div>
                      <div className="sm:col-span-2 text-amber-800">Score types are independent and not directly comparable across dense/BM25/RRF/reranker.</div>
                    </div>
                    {retrieval.results.length === 0 ? <p className="text-sm text-slate-500">No results.</p> : (
                      <div className="space-y-2">
                        {retrieval.results.map((r) => (
                          <details key={`${r.rank}-${r.point_id}`} className="rounded-lg border border-slate-200 p-3">
                            <summary className="cursor-pointer text-sm"><span className="font-medium">#{r.rank}</span> <span className="text-slate-500">· {r.section || "(no section)"} · score {r.score ?? "—"} ({r.score_type})</span></summary>
                            <div className="mt-2 grid gap-2 text-xs sm:grid-cols-2">
                              <div><span className="text-slate-500">point_id:</span> <span className="font-mono break-all">{r.point_id}</span></div>
                              <div><span className="text-slate-500">chunk_index/source:</span> {r.chunk_index ?? "—"} / {r.source ?? "—"}</div>
                              <div><span className="text-slate-500">dense:</span> {r.dense_score ?? "—"} (rank {r.dense_rank ?? "—"})</div>
                              <div><span className="text-slate-500">bm25:</span> {r.bm25_score ?? "—"} (rank {r.bm25_rank ?? "—"})</div>
                              <div><span className="text-slate-500">rrf:</span> {r.rrf_score ?? "—"}</div>
                              <div><span className="text-slate-500">reranker:</span> {r.reranker_score ?? "—"}</div>
                            </div>
                            <pre className="mt-2 whitespace-pre-wrap rounded bg-slate-50 p-2 text-xs">{r.text}</pre>
                          </details>
                        ))}
                      </div>
                    )}
                  </div>
                ) : <p className="text-sm text-slate-500">No retrieval run yet.</p>}
              </div>
            ) : null}

            {experiment && stage === "validation" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <h2 className="text-lg font-semibold">5. Validation</h2>
                <p className="text-sm text-slate-600">Deterministic provenance/citation checks over indexed sandbox points. Semantic/legal support is <strong>not</strong> proven here.</p>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm sm:col-span-2">Index fingerprint<input value={indexFingerprint} onChange={(e) => setIndexFingerprint(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" /></label>
                  <label className="text-sm">Retrieval run ID (optional)
                    <input value={validateRunId} onChange={(e) => setValidateRunId(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" placeholder="Use a successful retrieval run" list="retrieval-run-ids" />
                    <datalist id="retrieval-run-ids">{(experiment?.runs ?? []).filter((r)=>r.stage==="retrieval" && r.status==="succeeded").map((r)=><option key={r.id} value={r.id}>{r.config.strategy as string} {shortId(r.id)}</option>)}</datalist>
                  </label>
                  <label className="text-sm">Point IDs (optional, comma/newline separated)<textarea value={validatePointIds} onChange={(e) => setValidatePointIds(e.target.value)} rows={3} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" placeholder="Leave empty when using retrieval run ID" /></label>
                </div>
                <p className="text-xs text-amber-800">Provide either retrieval_run_id or point_ids (not both). Validation enforces owner+experiment+document+index fingerprint scope.</p>
                <button disabled={!canRun || !selectedDoc || !indexFingerprint.trim() || (!validateRunId.trim() && !validatePointIds.trim())} onClick={() => { if (!experiment || !selectedDoc) return; const ids = validatePointIds.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean); void act("validate", () => validateSandbox(experiment.id, { document_id: selectedDoc.id, index_fingerprint: indexFingerprint.trim(), retrieval_run_id: validateRunId.trim() || undefined, point_ids: validateRunId.trim() ? undefined : ids }), (r) => { setValidation(r); setNotice(`Validation completed (${r.passed_count}/${r.chunk_count} passed deterministic checks).`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Run validation</button>
                {validation ? (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm">
                      <div className="flex flex-wrap gap-2 items-center">
                        <Badge toneName={validation.failed_count === 0 ? "good" : "warn"}>{validation.failed_count === 0 ? "deterministic pass" : "issues found"}</Badge>
                        <span className="text-slate-700">passed {validation.passed_count}/{validation.chunk_count}</span>
                        <span className="text-slate-500">run {shortId(validation.run_id)}</span>
                      </div>
                      <p className="mt-2 text-xs text-slate-600">Semantic support status is <code>{String(validation.summary.semantic_support_status ?? "review_required")}</code>. Deterministic checks do not establish legal correctness or that a chunk supports a legal conclusion.</p>
                    </div>
                    <div className="space-y-2">
                      {validation.results.map((r) => (
                        <div key={r.point_id} className="rounded-lg border border-slate-200 p-3 text-xs">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono break-all">{r.point_id}</span>
                            <Badge toneName={r.deterministic_pass ? "good" : "bad"}>{r.deterministic_pass ? "pass" : "fail"}</Badge>
                            <Badge toneName="warn">{r.semantic_support_status}</Badge>
                          </div>
                          <div className="mt-2 grid gap-1 sm:grid-cols-2 text-slate-700">
                            <div>belongs experiment/owner/doc: {String(r.belongs_to_experiment)}/{String(r.belongs_to_owner)}/{String(r.belongs_to_document)}</div>
                            <div>fingerprint/source/provenance: {String(r.index_fingerprint_match)}/{String(r.source_matches_document)}/{String(r.provenance_present)}</div>
                            <div>jurisdiction applicability: {r.jurisdiction_applicable}</div>
                            <div>effective-date applicability: {r.effective_date_applicable}</div>
                          </div>
                          {r.notes.length ? <ul className="mt-2 list-disc pl-4 text-amber-800">{r.notes.map((n, i) => <li key={i}>{n}</li>)}</ul> : null}
                        </div>
                      ))}
                    </div>
                  </div>
                ) : <p className="text-sm text-slate-500">No validation run yet.</p>}
              </div>
            ) : null}

            {experiment && stage === "evaluation" ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
                <h2 className="text-lg font-semibold">6. Evaluation</h2>
                <p className="text-sm text-slate-600">Runs retrieval evaluation against a <strong>supplied labelled dataset</strong>. No labels are generated. Metrics measure retrieval quality, not legal correctness.</p>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="text-sm">Dataset name<input value={evalName} onChange={(e) => setEvalName(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" /></label>
                  <label className="text-sm">Strategy
                    <select value={strategy} onChange={(e) => setStrategy(e.target.value as RagRetrievalStrategy)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5">
                      <option value="dense">Dense</option>
                      <option value="bm25">BM25</option>
                      <option value="hybrid_rrf">Hybrid RRF</option>
                      <option value="hybrid_rerank">Hybrid RRF + reranking</option>
                    </select>
                  </label>
                  <label className="text-sm">Top K (1-20)<input type="number" min={1} max={20} value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5" /></label>
                  <label className="text-sm">Index fingerprint<input value={indexFingerprint} onChange={(e) => setIndexFingerprint(e.target.value)} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" /></label>
                  <label className="text-sm sm:col-span-2">Labelled queries (JSON array)
                    <textarea value={evalJson} onChange={(e) => setEvalJson(e.target.value)} rows={10} className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 font-mono text-xs" />
                  </label>
                </div>
                <p className="text-xs text-slate-500">Each query needs <code>query_id</code>, <code>query</code>, and <code>relevant_point_ids</code> or <code>relevant_chunk_indexes</code>. Ground truth is supplied by you.</p>
                <button disabled={!canRun || !selectedDoc || !indexFingerprint.trim()} onClick={() => { if (!experiment || !selectedDoc) return; void act("evaluate", async () => { const queries = JSON.parse(evalJson); return evaluateSandbox(experiment.id, { document_id: selectedDoc.id, index_fingerprint: indexFingerprint.trim(), strategy, top_k: topK, dataset_name: evalName.trim() || "inline", queries }); }, (r) => { setEvaluation(r); setNotice(`Evaluation completed (${String(r.diagnostics.query_count ?? "")} queries).`); }); }} className="rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50">Run evaluation</button>
                {evaluation ? (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm grid gap-2 sm:grid-cols-2">
                      <div><span className="text-slate-500">dataset:</span> {evaluation.dataset_name} <span className="font-mono text-xs text-slate-500">({evaluation.dataset_hash.slice(0, 12)}…)</span></div>
                      <div><span className="text-slate-500">strategy/top_k:</span> {evaluation.strategy} / {evaluation.top_k}</div>
                      <div className="sm:col-span-2"><span className="text-slate-500">index fingerprint:</span> <span className="font-mono text-xs break-all">{evaluation.index_fingerprint}</span></div>
                      <div className="sm:col-span-2 text-xs text-slate-600">Ground truth supplied: {String(evaluation.diagnostics.ground_truth_supplied)}. Synthetic labels generated: {String(evaluation.diagnostics.synthetic_labels_generated)}.</div>
                    </div>
                    <div className="grid gap-2 sm:grid-cols-5">
                      {(["recall_at_5","recall_at_10","precision_at_5","mrr","ndcg_at_5"] as const).map((k) => (
                        <div key={k} className="rounded-lg border border-slate-200 p-3">
                          <div className="text-xs text-slate-500">{k}</div>
                          <div className="text-lg font-semibold">{String(evaluation.metrics[k] ?? "—")}</div>
                        </div>
                      ))}
                    </div>
                    <div className="space-y-2">
                      <h3 className="font-medium">Per-query results</h3>
                      {evaluation.per_query.map((q, i) => (
                        <details key={String(q.query_id ?? i)} className="rounded-lg border border-slate-200 p-3 text-xs">
                          <summary className="cursor-pointer text-sm"><span className="font-medium">{String(q.query_id ?? i)}</span> <span className="text-slate-500">· recall@5 {String(q.recall_at_5)} · mrr {String(q.mrr)}</span></summary>
                          <div className="mt-2 space-y-1">
                            <div><span className="text-slate-500">query:</span> {String(q.query ?? "")}</div>
                            <div><span className="text-slate-500">relevant ranks:</span> {JSON.stringify(q.relevant_ranks ?? [])}</div>
                            <div><span className="text-slate-500">retrieved point IDs:</span> <span className="font-mono break-all">{JSON.stringify(q.retrieved_point_ids ?? [])}</span></div>
                            <div><span className="text-slate-500">judgments:</span> {JSON.stringify(q.judgments ?? [])}</div>
                          </div>
                        </details>
                      ))}
                    </div>
                    <p className="text-xs text-amber-800">Evaluation measures retrieval performance against supplied relevance labels, not legal correctness.</p>
                  </div>
                ) : <p className="text-sm text-slate-500">No evaluation run yet.</p>}
              </div>
            ) : null}

            {experiment ? (
              <div className="rounded-xl border border-slate-200 bg-white p-5">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-semibold">Execution history</h2>
                    <p className="text-sm text-slate-600">Append-only run records from the backend. Historical runs are not overwritten.</p>
                  </div>
                  <button disabled={!canRun} onClick={() => { if (selectedId) void act("refresh", async () => getSandboxExperiment(selectedId), (e) => setExperiment(e)); }} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm">Refresh</button>
                </div>
                {experiment.runs.length === 0 ? <p className="mt-3 text-sm text-slate-500">No runs yet.</p> : (
                  <div className="mt-3 overflow-auto">
                    <table className="min-w-full text-left text-xs">
                      <thead className="text-slate-500 border-b border-slate-200">
                        <tr><th className="py-2 pr-3">time</th><th className="py-2 pr-3">stage</th><th className="py-2 pr-3">status</th><th className="py-2 pr-3">duration</th><th className="py-2 pr-3">fingerprint</th><th className="py-2 pr-3">summary</th></tr>
                      </thead>
                      <tbody>
                        {[...experiment.runs].reverse().map((r) => (
                          <tr key={r.id} className="border-b border-slate-100 align-top">
                            <td className="py-2 pr-3 whitespace-nowrap">{formatDate(r.created_at)}<div className="font-mono text-[10px] text-slate-400">{shortId(r.id)}</div></td>
                            <td className="py-2 pr-3">{r.stage}</td>
                            <td className="py-2 pr-3"><Badge toneName={runTone(r.status)}>{r.status}</Badge></td>
                            <td className="py-2 pr-3">{r.duration_ms ?? "—"} ms</td>
                            <td className="py-2 pr-3 font-mono break-all">{r.config_fingerprint ? shortId(r.config_fingerprint) : "—"}</td>
                            <td className="py-2 pr-3">
                              <details>
                                <summary className="cursor-pointer text-slate-700">config/result</summary>
                                <div className="mt-1 space-y-1">
                                  <div><span className="text-slate-500">config:</span> <span className="font-mono break-all">{JSON.stringify(r.config)}</span></div>
                                  <div><span className="text-slate-500">result:</span> <span className="font-mono break-all">{JSON.stringify(r.result_summary)}</span></div>
                                  {r.error_detail ? <div className="text-rose-700">{r.error_detail}</div> : null}
                                </div>
                              </details>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            ) : null}
          </section>
        </div>
      </div>
    </AppShell>
  );
}
