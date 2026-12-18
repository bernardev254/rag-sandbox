"""RAG sandbox service.

This service reuses existing RAG primitives but keeps all artifacts isolated:
- no production knowledge_document/version mutation
- no production Qdrant collection access
- no external consumer retrieval policy path
- append-only run records
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.core.errors import AppError, ConflictError, NotFoundError
from app.models.rag_sandbox import RagSandboxDocument, RagSandboxExperiment, RagSandboxRun
from app.rag.chunking import ChunkingConfig, chunk_document
from app.rag.loaders import SUPPORTED_KNOWLEDGE_EXTENSIONS, load_knowledge_document
from app.rag.retrieval import _rank_hits, _timed, rrf_fuse
from app.rag.sandbox_fingerprints import (
    CHUNKER_VERSION,
    chunk_fingerprint,
    evaluation_fingerprint,
    index_fingerprint,
    retrieval_fingerprint,
    sandbox_point_id,
    sha256_hex,
)
from app.sandbox.storage import LocalSandboxStorage
from app.sandbox.upload import read_upload_limited
from app.sandbox_rag.schemas import (
    RagSandboxChunkConfig,
    RagSandboxChunkPreviewItem,
    RagSandboxChunkPreviewResponse,
    RagSandboxIndexResponse,
)
from app.services.interfaces import EmbeddingProvider, RerankerProvider, VectorPoint, VectorStore
from app.services.sandbox_qdrant import get_sandbox_vector_store

MAX_NORMALIZED_EXCERPT_CHARS = 4000


def canonical_validation_config(config: dict[str, Any]) -> str:
    from app.rag.sandbox_fingerprints import canonical_json

    return canonical_json(config)


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "upload.bin").name
    cleaned = "".join(ch for ch in name if ch.isprintable() and ch not in {"/", "\\"}).strip()
    return cleaned or "upload.bin"


def _extension_allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_KNOWLEDGE_EXTENSIONS


class RagSandboxService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider | None = None,
        reranker_provider: RerankerProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.storage = LocalSandboxStorage(settings.storage_dir)
        self.embedding_provider = embedding_provider
        self.reranker_provider = reranker_provider
        self._vector_store = vector_store

    async def create_experiment(
        self, *, owner_id: str, name: str, description: str | None
    ) -> RagSandboxExperiment:
        experiment = RagSandboxExperiment(
            owner_id=owner_id, name=name.strip(), description=description
        )
        self.session.add(experiment)
        await self.session.commit()
        return await self.get_experiment(owner_id=owner_id, experiment_id=experiment.id)

    async def list_experiments(
        self, *, owner_id: str, include_deleted: bool = False
    ) -> list[tuple[RagSandboxExperiment, int, int]]:
        stmt = select(RagSandboxExperiment).where(RagSandboxExperiment.owner_id == owner_id)
        if not include_deleted:
            stmt = stmt.where(
                RagSandboxExperiment.deleted_at.is_(None),
                RagSandboxExperiment.deletion_status == "active",
            )
        stmt = stmt.order_by(RagSandboxExperiment.created_at.desc(), RagSandboxExperiment.id)
        experiments = list((await self.session.execute(stmt)).scalars().all())
        if not experiments:
            return []
        ids = [e.id for e in experiments]
        doc_counts = {
            row[0]: row[1]
            for row in (
                await self.session.execute(
                    select(RagSandboxDocument.experiment_id, func.count(RagSandboxDocument.id))
                    .where(RagSandboxDocument.experiment_id.in_(ids))
                    .group_by(RagSandboxDocument.experiment_id)
                )
            ).all()
        }
        run_counts = {
            row[0]: row[1]
            for row in (
                await self.session.execute(
                    select(RagSandboxRun.experiment_id, func.count(RagSandboxRun.id))
                    .where(RagSandboxRun.experiment_id.in_(ids))
                    .group_by(RagSandboxRun.experiment_id)
                )
            ).all()
        }
        return [
            (e, int(doc_counts.get(e.id, 0)), int(run_counts.get(e.id, 0))) for e in experiments
        ]

    async def get_experiment(
        self, *, owner_id: str, experiment_id: uuid.UUID, include_deleted: bool = False
    ) -> RagSandboxExperiment:
        experiment = await self.session.scalar(
            select(RagSandboxExperiment)
            .options(
                selectinload(RagSandboxExperiment.documents),
                selectinload(RagSandboxExperiment.runs),
            )
            .where(
                RagSandboxExperiment.id == experiment_id,
                RagSandboxExperiment.owner_id == owner_id,
            )
        )
        if experiment is None:
            raise NotFoundError("RAG sandbox experiment not found.")
        deleted = experiment.deleted_at is not None or experiment.deletion_status == "deleted"
        if deleted and not include_deleted:
            raise NotFoundError("RAG sandbox experiment not found.")
        experiment.runs.sort(key=lambda r: r.created_at, reverse=True)
        experiment.documents.sort(key=lambda d: d.created_at)
        return experiment

    async def _get_experiment_row(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        include_deleted: bool = False,
        allow_deleted: bool = False,
    ) -> RagSandboxExperiment:
        experiment = await self.session.scalar(
            select(RagSandboxExperiment).where(
                RagSandboxExperiment.id == experiment_id,
                RagSandboxExperiment.owner_id == owner_id,
            )
        )
        deleted = experiment is not None and (
            experiment.deleted_at is not None
            or experiment.deletion_status in {"deleted", "delete_pending", "delete_failed"}
        )
        if experiment is None or (deleted and not include_deleted):
            raise NotFoundError("RAG sandbox experiment not found.")
        if deleted and not allow_deleted:
            raise ConflictError("RAG sandbox experiment has been deleted.")
        return experiment

    async def upload_document(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        file,
        source: str | None = None,
        domain: str | None = None,
        document_type: str | None = None,
        jurisdiction: str | None = None,
        language: str | None = None,
    ) -> RagSandboxDocument:
        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        existing_count = await self.session.scalar(
            select(func.count(RagSandboxDocument.id)).where(
                RagSandboxDocument.experiment_id == experiment.id
            )
        )
        if int(existing_count or 0) >= self.settings.max_documents_per_experiment:
            raise ConflictError("Sandbox experiment document limit reached.")

        filename = _safe_filename(file.filename)
        if not _extension_allowed(filename):
            raise AppError(
                "Unsupported sandbox document type. Allowed: PDF, Markdown, TXT, HTML.",
                code="unsupported_file_type",
                status_code=400,
            )
        data = await read_upload_limited(file, self.settings.max_upload_size_bytes)
        digest = hashlib.sha256(data).hexdigest()
        document_id = uuid.uuid4()
        storage_key = await self.storage.save_original(
            document_id=str(experiment.id),
            version_id=str(document_id),
            filename=filename,
            data=data,
        )

        doc = RagSandboxDocument(
            id=document_id,
            experiment_id=experiment.id,
            owner_id=owner_id,
            filename=filename,
            content_type=file.content_type,
            size_bytes=len(data),
            sha256=digest,
            source=(source or filename).strip()[:1024],
            source_type="unknown",
            title=Path(filename).stem or filename,
            jurisdiction=jurisdiction,
            storage_key=storage_key,
            extraction_status="processing",
            document_metadata={
                "domain": (domain or "general").strip()[:128],
                "document_type": (document_type or "reference").strip()[:128],
                "language": (language or "en").strip()[:32],
                **({"jurisdiction": jurisdiction.strip()} if jurisdiction else {}),
            },
        )
        self.session.add(doc)
        await self.session.flush()

        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="ingestion",
            status="running",
            config={"filename": filename, "content_type": file.content_type},
            input_refs={"document_id": str(doc.id)},
            started_at=_now(),
        )
        self.session.add(run)
        await self.session.flush()

        try:
            loaded, page_count = await self._extract_loaded_document(
                filename=filename, data=data, source=doc.source
            )
            normalized_key = await self.storage.save_original(
                document_id=str(experiment.id),
                version_id=str(document_id),
                filename="normalized.txt",
                data=loaded.text.encode("utf-8"),
            )
            doc.source_type = loaded.source_type
            doc.title = (loaded.title or doc.title)[:512]
            doc.jurisdiction = jurisdiction or loaded.jurisdiction
            doc.normalized_storage_key = normalized_key
            doc.extraction_status = "extracted"
            doc.page_count = page_count
            doc.extracted_char_count = len(loaded.text)
            doc.normalized_excerpt = loaded.text[:MAX_NORMALIZED_EXCERPT_CHARS]
            doc.document_metadata = {
                **loaded.metadata,
                "domain": (domain or "general").strip()[:128],
                "document_type": (document_type or "reference").strip()[:128],
                "language": (language or "en").strip()[:32],
                **({"jurisdiction": doc.jurisdiction} if doc.jurisdiction else {}),
            }
            doc.error_detail = None
            run.status = "succeeded"
            run.result_summary = {
                "document_id": str(doc.id),
                "filename": filename,
                "sha256": digest,
                "page_count": page_count,
                "extracted_char_count": len(loaded.text),
                "source_type": loaded.source_type,
                "jurisdiction": doc.jurisdiction,
            }
            run.artifact_refs = {
                "storage_key": storage_key,
                "normalized_storage_key": normalized_key,
            }
        except Exception as exc:  # noqa: BLE001
            doc.extraction_status = "failed"
            doc.error_detail = str(exc)[:4000]
            run.status = "failed"
            run.error_detail = str(exc)[:4000]
            run.result_summary = {"document_id": str(doc.id), "filename": filename}
        finally:
            run.finished_at = _now()
            run.duration_ms = int(
                (run.finished_at - (run.started_at or run.finished_at)).total_seconds() * 1000
            )
            experiment.updated_at = _now()
            await self.session.commit()
            await self.session.refresh(doc)

        return doc

    async def _extract_loaded_document(self, *, filename: str, data: bytes, source: str):
        suffix = Path(filename).suffix or ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            loaded = await load_knowledge_document(Path(tmp.name), source=source)
        page_count = None
        # Preserve page count for PDF where loader metadata knows it.
        meta_pages = (
            loaded.metadata.get("page_count") if isinstance(loaded.metadata, dict) else None
        )
        if isinstance(meta_pages, int):
            page_count = meta_pages
        return loaded, page_count

    async def get_document(
        self, *, owner_id: str, experiment_id: uuid.UUID, document_id: uuid.UUID
    ) -> RagSandboxDocument:
        doc = await self.session.scalar(
            select(RagSandboxDocument).where(
                RagSandboxDocument.id == document_id,
                RagSandboxDocument.experiment_id == experiment_id,
                RagSandboxDocument.owner_id == owner_id,
            )
        )
        if doc is None:
            raise NotFoundError("RAG sandbox document not found.")
        return doc

    async def chunk_preview(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        chunk_config: RagSandboxChunkConfig,
    ) -> RagSandboxChunkPreviewResponse:
        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        doc = await self.get_document(
            owner_id=owner_id, experiment_id=experiment_id, document_id=document_id
        )
        if doc.extraction_status != "extracted" or not doc.normalized_storage_key:
            raise ConflictError("Document extraction must succeed before chunk preview.")

        text = (await self.storage.read_original(doc.normalized_storage_key)).decode("utf-8")
        config = ChunkingConfig(
            max_chars=chunk_config.max_chars, overlap_chars=chunk_config.overlap_chars
        )
        chunks = chunk_document(text, source=doc.source, config=config, version_salt=str(doc.id))
        if len(chunks) > self.settings.max_chunks_preview:
            raise AppError(
                f"Chunk preview exceeds max_chunks_preview ({self.settings.max_chunks_preview}).",
                code="sandbox_limit_exceeded",
                status_code=400,
            )

        fp = chunk_fingerprint(
            document_sha256=doc.sha256,
            max_chars=config.max_chars,
            overlap_chars=config.overlap_chars,
        )
        point_items: list[RagSandboxChunkPreviewItem] = []
        for chunk in chunks:
            point_items.append(
                RagSandboxChunkPreviewItem(
                    chunk_index=chunk.index,
                    section=chunk.section,
                    text=chunk.text,
                    char_count=chunk.char_count,
                    content_sha256=sha256_hex(chunk.text),
                    embedding_text_preview=chunk.embedding_text(doc.title)[:500],
                    preview_chunk_id=sandbox_point_id(
                        experiment_id=experiment.id,
                        sandbox_document_id=doc.id,
                        index_fingerprint=f"preview:{fp}",
                        chunk_index=chunk.index,
                        section=chunk.section,
                        chunk_text=chunk.text,
                    ),
                )
            )
        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="chunking",
            status="succeeded",
            config={
                "chunk": {"max_chars": config.max_chars, "overlap_chars": config.overlap_chars},
                "chunker_version": CHUNKER_VERSION,
                "editable_parameters": ["max_chars", "overlap_chars"],
            },
            config_fingerprint=fp,
            input_refs={"document_id": str(doc.id), "document_sha256": doc.sha256},
            result_summary={"chunk_count": len(point_items)},
            artifact_refs={},
            started_at=_now(),
            finished_at=_now(),
            duration_ms=0,
        )
        self.session.add(run)
        experiment.updated_at = _now()
        await self.session.commit()
        await self.session.refresh(run)

        return RagSandboxChunkPreviewResponse(
            experiment_id=experiment.id,
            document_id=doc.id,
            run_id=run.id,
            chunk_fingerprint=fp,
            config=run.config,
            fixed_behaviors={
                "section_aware_chunking": True,
                "heading_preservation": True,
                "sentence_boundary_preservation": True,
                "minimum_chunk_size": "not_configurable_current_chunker",
                "chunker_version": CHUNKER_VERSION,
            },
            chunk_count=len(point_items),
            chunks=point_items,
        )

    def _vector_store_client(self) -> VectorStore:
        if self._vector_store is not None:
            return self._vector_store
        # Runtime guard: server-side sandbox collection only.
        self._vector_store = get_sandbox_vector_store(self.settings)
        return self._vector_store

    async def index_document(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        chunk_config: RagSandboxChunkConfig,
    ) -> RagSandboxIndexResponse:
        if self.embedding_provider is None:
            raise AppError(
                "Embedding provider is required for sandbox indexing.",
                code="configuration_error",
                status_code=500,
            )
        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        doc = await self.get_document(
            owner_id=owner_id, experiment_id=experiment_id, document_id=document_id
        )
        if doc.extraction_status != "extracted" or not doc.normalized_storage_key:
            raise ConflictError("Document extraction must succeed before indexing.")

        config = ChunkingConfig(
            max_chars=chunk_config.max_chars, overlap_chars=chunk_config.overlap_chars
        )
        chunk_fp = chunk_fingerprint(
            document_sha256=doc.sha256,
            max_chars=config.max_chars,
            overlap_chars=config.overlap_chars,
        )
        index_fp = index_fingerprint(
            chunk_fingerprint=chunk_fp,
            embedding_model=self.embedding_provider.model,
            dense_vector_name=self.settings.qdrant_dense_vector_name,
            sparse_vector_name=self.settings.qdrant_sparse_vector_name,
            bm25_model=self.settings.qdrant_bm25_model,
        )
        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="indexing",
            status="running",
            config={
                "chunk": {"max_chars": config.max_chars, "overlap_chars": config.overlap_chars},
                "chunker_version": CHUNKER_VERSION,
                "embedding_model": self.embedding_provider.model,
                "vector_schema": {
                    "dense_vector_name": self.settings.qdrant_dense_vector_name,
                    "sparse_vector_name": self.settings.qdrant_sparse_vector_name,
                    "bm25_model": self.settings.qdrant_bm25_model,
                },
            },
            config_fingerprint=index_fp,
            input_refs={
                "document_id": str(doc.id),
                "document_sha256": doc.sha256,
                "chunk_fingerprint": chunk_fp,
            },
            started_at=_now(),
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)

        started = _now()
        try:
            text = (await self.storage.read_original(doc.normalized_storage_key)).decode("utf-8")
            chunks = chunk_document(
                text, source=doc.source, config=config, version_salt=str(doc.id)
            )
            if not chunks:
                raise AppError(
                    "Sandbox document produced no chunks.",
                    code="validation_error",
                    status_code=400,
                )

            # Embed in batches; no indexing writes before all embeddings are ready.
            vectors: list[list[float]] = []
            for start in range(0, len(chunks), self.settings.knowledge_embedding_batch_size):
                batch = chunks[start : start + self.settings.knowledge_embedding_batch_size]
                batch_vectors = await self.embedding_provider.embed_documents(
                    [chunk.embedding_text(doc.title) for chunk in batch]
                )
                if len(batch_vectors) != len(batch):
                    raise AppError(
                        "Embedding provider returned unexpected vector count.",
                        code="embedding_failed",
                        status_code=502,
                    )
                vectors.extend(batch_vectors)

            dimensions = len(vectors[0])
            if dimensions <= 0 or any(len(v) != dimensions for v in vectors):
                raise AppError(
                    "Embedding dimensions were inconsistent.",
                    code="embedding_failed",
                    status_code=502,
                )

            store = self._vector_store_client()
            await store.ensure_collection(dimensions)

            points: list[VectorPoint] = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                point_id = str(
                    sandbox_point_id(
                        experiment_id=experiment.id,
                        sandbox_document_id=doc.id,
                        index_fingerprint=index_fp,
                        chunk_index=chunk.index,
                        section=chunk.section,
                        chunk_text=chunk.text,
                    )
                )
                payload = {
                    # Sandbox isolation markers (never production knowledge).
                    "scope": "rag_sandbox",
                    "experiment_id": str(experiment.id),
                    "sandbox_document_id": str(doc.id),
                    "owner_id": owner_id,
                    "config_fingerprint": index_fp,
                    "chunk_fingerprint": chunk_fp,
                    "category": "sandbox_knowledge",
                    "lifecycle_status": "sandbox_indexed",
                    "retrieval_eligible": False,
                    # Retrieval/index metadata.
                    "document_id": str(doc.id),
                    "chunk_id": point_id,
                    "source": doc.source,
                    "source_type": doc.source_type,
                    "title": doc.title,
                    "section": chunk.section,
                    "jurisdiction": doc.jurisdiction,
                    "chunk_index": chunk.index,
                    "char_count": chunk.char_count,
                    "text": chunk.text,
                    "text_preview": chunk.text[:240],
                    "content_sha256": sha256_hex(chunk.text),
                    "embedding_model": self.embedding_provider.model,
                    "embedding_dimensions": dimensions,
                }
                points.append(
                    VectorPoint(id=point_id, vector=vector, payload=payload, sparse_text=chunk.text)
                )

            # Idempotent upsert: same IDs + same payload/vector config => same points.
            await store.upsert(points)

            finished = _now()
            duration_ms = int((finished - started).total_seconds() * 1000)
            run.status = "succeeded"
            run.finished_at = finished
            run.duration_ms = duration_ms
            run.error_detail = None
            run.result_summary = {
                "chunk_count": len(chunks),
                "indexed_point_count": len(points),
                "failed_point_count": 0,
                "embedding_model": self.embedding_provider.model,
                "embedding_dimensions": dimensions,
                "collection": self.settings.qdrant_collection_name,
                "idempotent_upsert": True,
            }
            run.artifact_refs = {
                "point_ids_sample": [p.id for p in points[:5]],
                "storage": {
                    "collection": self.settings.qdrant_collection_name,
                    "dense_vector_name": self.settings.qdrant_dense_vector_name,
                    "sparse_vector_name": self.settings.qdrant_sparse_vector_name,
                    "dashboard_url": self.settings.qdrant_dashboard_target(),
                },
            }
            experiment.updated_at = _now()
            await self.session.commit()

            return RagSandboxIndexResponse(
                experiment_id=experiment.id,
                document_id=doc.id,
                run_id=run.id,
                chunk_fingerprint=chunk_fp,
                index_fingerprint=index_fp,
                embedding_model=self.embedding_provider.model,
                embedding_dimensions=dimensions,
                dense_vector_name=self.settings.qdrant_dense_vector_name,
                sparse_vector_name=self.settings.qdrant_sparse_vector_name,
                bm25_model=self.settings.qdrant_bm25_model,
                collection=self.settings.qdrant_collection_name,
                chunk_count=len(chunks),
                indexed_point_count=len(points),
                failed_point_count=0,
                duration_ms=duration_ms,
                payload_schema={
                    "required": [
                        "scope",
                        "experiment_id",
                        "sandbox_document_id",
                        "config_fingerprint",
                        "chunk_fingerprint",
                        "category",
                        "lifecycle_status",
                        "retrieval_eligible",
                        "chunk_id",
                        "source",
                        "text",
                    ]
                },
                storage={
                    "collection": self.settings.qdrant_collection_name,
                    "dense_vector_name": self.settings.qdrant_dense_vector_name,
                    "sparse_vector_name": self.settings.qdrant_sparse_vector_name,
                    "dashboard_url": self.settings.qdrant_dashboard_target(),
                    "point_ids_sample": [p.id for p in points[:5]],
                    "indexed_point_count": len(points),
                    "note": "No public Qdrant inspection endpoint; use dashboard URL or sandbox retrieval/validation for evidence.",
                },
            )
        except AppError as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = exc.message[:4000]
            run.result_summary = {
                "chunk_count": 0,
                "indexed_point_count": 0,
                "failed_point_count": 0,
            }
            await self.session.commit()
            raise
        except Exception as exc:  # noqa: BLE001
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = str(exc)[:4000]
            run.result_summary = {
                "chunk_count": 0,
                "indexed_point_count": 0,
                "failed_point_count": 0,
            }
            await self.session.commit()
            raise AppError(
                "Sandbox indexing failed.",
                code="sandbox_index_failed",
                status_code=500,
            ) from exc

    async def _require_successful_index(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        index_fingerprint: str,
    ) -> RagSandboxRun:
        run = await self.session.scalar(
            select(RagSandboxRun)
            .where(
                RagSandboxRun.owner_id == owner_id,
                RagSandboxRun.experiment_id == experiment_id,
                RagSandboxRun.stage == "indexing",
                RagSandboxRun.status == "succeeded",
                RagSandboxRun.config_fingerprint == index_fingerprint,
            )
            .order_by(RagSandboxRun.created_at.desc(), RagSandboxRun.id.desc())
            .limit(1)
        )
        if run is None:
            any_failed = await self.session.scalar(
                select(RagSandboxRun.id)
                .where(
                    RagSandboxRun.owner_id == owner_id,
                    RagSandboxRun.experiment_id == experiment_id,
                    RagSandboxRun.stage == "indexing",
                    RagSandboxRun.config_fingerprint == index_fingerprint,
                    RagSandboxRun.status == "failed",
                )
                .limit(1)
            )
            if any_failed is not None:
                raise ConflictError(
                    "Index fingerprint has no successful indexing run (latest attempt failed)."
                )
            raise NotFoundError("No successful sandbox index found for the requested fingerprint.")
        refs = run.input_refs or {}
        if str(refs.get("document_id")) != str(document_id):
            raise ConflictError("Index fingerprint does not belong to the requested document.")
        return run

    async def _execute_retrieval(
        self,
        *,
        experiment: RagSandboxExperiment,
        doc: RagSandboxDocument,
        index_fingerprint_value: str,
        query: str,
        strategy: str,
        top_k: int,
    ) -> dict[str, Any]:
        from app.core.errors import ConfigurationError, ServiceUnavailableError
        from app.rag.retrieval import _candidate_text
        from app.services.interfaces import SearchFilter

        if self.embedding_provider is None:
            raise AppError(
                "Embedding provider is required for sandbox retrieval.",
                code="configuration_error",
                status_code=500,
            )
        if strategy not in {"dense", "bm25", "hybrid_rrf", "hybrid_rerank"}:
            raise AppError(
                "Unsupported retrieval strategy.", code="validation_error", status_code=400
            )

        isolation = {
            "scope": "rag_sandbox",
            "experiment_id": str(experiment.id),
            "owner_id": experiment.owner_id,
            "config_fingerprint": index_fingerprint_value,
            "sandbox_document_id": str(doc.id),
        }
        qfilter = SearchFilter(**isolation)

        store = self._vector_store_client()
        vector = await self.embedding_provider.embed_query(query)
        await store.ensure_collection(len(vector))

        dense_hits = []
        lexical_hits = []
        dense_ms = None
        lexical_ms = None
        rerank_ms = None
        reranked = False

        if strategy in {"dense", "hybrid_rrf", "hybrid_rerank"}:
            dense_hits, dense_ms = await _timed(
                store.search_dense(
                    vector, limit=self.settings.rag_dense_limit, query_filter=qfilter
                )
            )
        if strategy in {"bm25", "hybrid_rrf", "hybrid_rerank"}:
            lexical_hits, lexical_ms = await _timed(
                store.search_lexical(
                    query, limit=self.settings.rag_lexical_limit, query_filter=qfilter
                )
            )

        if strategy == "dense":
            candidates = _rank_hits(dense_hits, lexical=False)[:top_k]
            primary_score_type = "dense_cosine_similarity"
        elif strategy == "bm25":
            candidates = _rank_hits(lexical_hits, lexical=True)[:top_k]
            primary_score_type = "bm25_score"
        else:
            fused = rrf_fuse(dense_hits, lexical_hits, k=self.settings.rag_rrf_k)
            candidates = fused[: self.settings.rag_fusion_limit]
            primary_score_type = "rrf_score"
            if strategy == "hybrid_rerank":
                if self.reranker_provider is None:
                    raise ConfigurationError(
                        "Reranker provider is required for hybrid_rerank strategy.",
                        details={"missing": ["JINA_API_KEY", "JINA_RERANKER_MODEL"]},
                    )
                rerank_started = _now()
                try:
                    results = await self.reranker_provider.rerank(
                        query,
                        [_candidate_text(c) for c in candidates],
                        top_n=min(self.settings.rag_rerank_limit, len(candidates)),
                    )
                except ServiceUnavailableError:
                    raise
                rerank_ms = int((_now() - rerank_started).total_seconds() * 1000)
                reranked = True
                reranked_candidates = []
                for result in results:
                    if result.index < 0 or result.index >= len(candidates):
                        raise ServiceUnavailableError(
                            "Reranker returned an out-of-range document index.",
                            code="jina_rerank_failed",
                        )
                    cand = candidates[result.index]
                    cand.rerank_score = result.score
                    reranked_candidates.append(cand)
                reranked_candidates.sort(key=lambda c: (-(c.rerank_score or 0.0), c.chunk_id))
                candidates = reranked_candidates
                primary_score_type = "reranker_score"
            candidates = candidates[:top_k]

        results_payload = []
        for rank, c in enumerate(candidates, start=1):
            score = None
            if primary_score_type == "dense_cosine_similarity":
                score = c.dense_score
            elif primary_score_type == "bm25_score":
                score = c.lexical_score
            elif primary_score_type == "rrf_score":
                score = c.rrf_score
            elif primary_score_type == "reranker_score":
                score = c.rerank_score
            results_payload.append(
                {
                    "rank": rank,
                    "point_id": str(c.payload.get("chunk_id") or c.chunk_id),
                    "chunk_index": c.payload.get("chunk_index"),
                    "section": c.payload.get("section"),
                    "text": str(c.payload.get("text") or ""),
                    "source": c.payload.get("source"),
                    "score_type": primary_score_type,
                    "score": score,
                    "dense_score": c.dense_score,
                    "dense_rank": c.dense_rank,
                    "bm25_score": c.lexical_score,
                    "bm25_rank": c.lexical_rank,
                    "rrf_score": (
                        c.rrf_score if strategy in {"hybrid_rrf", "hybrid_rerank"} else None
                    ),
                    "reranker_score": c.rerank_score,
                }
            )

        diagnostics = {
            "strategy": strategy,
            "primary_score_type": primary_score_type,
            "score_scales_independent": True,
            "index_fingerprint": index_fingerprint_value,
            "isolation_filter": isolation,
            "dense_candidates": len(dense_hits),
            "lexical_candidates": len(lexical_hits),
            "fused_candidates": (
                len({(h.payload.get("chunk_id") or h.id) for h in dense_hits + lexical_hits})
                if strategy.startswith("hybrid")
                else len(candidates)
            ),
            "reranked": reranked,
            "dense_ms": dense_ms,
            "lexical_ms": lexical_ms,
            "rerank_ms": rerank_ms,
            "rrf_k": self.settings.rag_rrf_k,
        }
        return {"results": results_payload, "diagnostics": diagnostics, "isolation": isolation}

    async def retrieve(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        index_fingerprint_value: str,
        query: str,
        strategy: str,
        top_k: int,
    ):
        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        doc = await self.get_document(
            owner_id=owner_id, experiment_id=experiment_id, document_id=document_id
        )
        index_run = await self._require_successful_index(
            owner_id=owner_id,
            experiment_id=experiment.id,
            document_id=doc.id,
            index_fingerprint=index_fingerprint_value,
        )
        indexed_model = ((index_run.config or {}).get("embedding_model"))
        if indexed_model and getattr(self.embedding_provider, "model", None) != indexed_model:
            from app.services.providers import get_embedding_provider_for_model
            self.embedding_provider = get_embedding_provider_for_model(str(indexed_model))

        config = {
            "query": query,
            "strategy": strategy,
            "top_k": top_k,
            "index_fingerprint": index_fingerprint_value,
            "embedding_model": getattr(self.embedding_provider, "model", None),
            "reranker_model": getattr(self.reranker_provider, "model", None),
            "candidate_limits": {
                "dense": self.settings.rag_dense_limit,
                "lexical": self.settings.rag_lexical_limit,
                "fusion": self.settings.rag_fusion_limit,
                "rerank": self.settings.rag_rerank_limit,
            },
            "rrf_k": self.settings.rag_rrf_k,
        }
        fp = retrieval_fingerprint(
            index_fingerprint=index_fingerprint_value,
            strategy=strategy,
            filters={
                "scope": "rag_sandbox",
                "experiment_id": str(experiment.id),
                "owner_id": owner_id,
                "config_fingerprint": index_fingerprint_value,
                "sandbox_document_id": str(doc.id),
            },
            top_k=top_k,
            rerank_enabled=(strategy == "hybrid_rerank"),
            reranker_model=getattr(self.reranker_provider, "model", None),
            candidate_limits=config["candidate_limits"],
        )

        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="retrieval",
            status="running",
            config=config,
            config_fingerprint=fp,
            input_refs={"document_id": str(doc.id), "index_fingerprint": index_fingerprint_value},
            started_at=_now(),
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)

        started = _now()
        try:
            payload = await self._execute_retrieval(
                experiment=experiment,
                doc=doc,
                index_fingerprint_value=index_fingerprint_value,
                query=query,
                strategy=strategy,
                top_k=top_k,
            )
            finished = _now()
            duration_ms = int((finished - started).total_seconds() * 1000)
            payload["diagnostics"]["total_ms"] = duration_ms
            run.status = "succeeded"
            run.finished_at = finished
            run.duration_ms = duration_ms
            run.result_summary = {
                "result_count": len(payload["results"]),
                "strategy": strategy,
                "index_fingerprint": index_fingerprint_value,
            }
            run.artifact_refs = {"result_point_ids": [r["point_id"] for r in payload["results"]]}
            experiment.updated_at = _now()
            await self.session.commit()
            return {
                "experiment_id": experiment.id,
                "document_id": doc.id,
                "run_id": run.id,
                "index_fingerprint": index_fingerprint_value,
                "strategy": strategy,
                "query": query,
                "top_k": top_k,
                "results": payload["results"],
                "diagnostics": payload["diagnostics"],
            }
        except AppError as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = exc.message[:4000]
            run.result_summary = {"error_code": exc.code}
            await self.session.commit()
            raise
        except Exception as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = str(exc)[:4000]
            run.result_summary = {"error": "sandbox_retrieval_failed"}
            await self.session.commit()
            raise AppError(
                "Sandbox retrieval failed.", code="sandbox_retrieval_failed", status_code=500
            ) from exc

    async def validate_retrieval(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        index_fingerprint_value: str,
        retrieval_run_id: uuid.UUID | None,
        point_ids: list[str],
    ) -> dict[str, Any]:
        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        doc = await self.get_document(
            owner_id=owner_id, experiment_id=experiment_id, document_id=document_id
        )
        await self._require_successful_index(
            owner_id=owner_id,
            experiment_id=experiment.id,
            document_id=doc.id,
            index_fingerprint=index_fingerprint_value,
        )

        target_point_ids = list(point_ids)
        retrieval_run_ref: uuid.UUID | None = None
        if retrieval_run_id is not None:
            run = await self.session.scalar(
                select(RagSandboxRun).where(
                    RagSandboxRun.id == retrieval_run_id,
                    RagSandboxRun.experiment_id == experiment.id,
                    RagSandboxRun.owner_id == owner_id,
                    RagSandboxRun.stage == "retrieval",
                )
            )
            if run is None:
                raise NotFoundError("Retrieval run not found for this experiment.")
            if run.status != "succeeded":
                raise ConflictError("Validation requires a successful retrieval run.")
            if run.input_refs.get("document_id") != str(doc.id):
                raise ConflictError("Retrieval run does not belong to the requested document.")
            if run.config.get("index_fingerprint") != index_fingerprint_value:
                raise ConflictError("Retrieval run index fingerprint does not match.")
            target_point_ids = [
                str(pid) for pid in (run.artifact_refs or {}).get("result_point_ids", []) if pid
            ]
            retrieval_run_ref = run.id

        if not target_point_ids:
            raise AppError(
                "No retrieval point IDs to validate.", code="validation_error", status_code=400
            )

        config = {
            "index_fingerprint": index_fingerprint_value,
            "retrieval_run_id": str(retrieval_run_ref) if retrieval_run_ref else None,
            "point_ids": target_point_ids,
            "validator_version": "sandbox.validation.v1",
        }
        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="validation",
            status="running",
            config=config,
            config_fingerprint=sha256_hex(canonical_validation_config(config)),
            input_refs={"document_id": str(doc.id), "index_fingerprint": index_fingerprint_value},
            started_at=_now(),
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)

        started = _now()
        try:
            store = self._vector_store_client()
            hits = await store.retrieve_points(target_point_ids)
            by_id = {hit.id: hit.payload for hit in hits}

            results = []
            for point_id in target_point_ids:
                payload = by_id.get(point_id)
                notes: list[str] = []
                if payload is None:
                    results.append(
                        {
                            "point_id": point_id,
                            "chunk_id_present": False,
                            "belongs_to_experiment": False,
                            "belongs_to_owner": False,
                            "belongs_to_document": False,
                            "index_fingerprint_match": False,
                            "source_present": False,
                            "source_matches_document": False,
                            "provenance_present": False,
                            "jurisdiction_applicable": "unresolved",
                            "effective_date_applicable": "unresolved",
                            "deterministic_pass": False,
                            "semantic_support_status": "review_required",
                            "notes": ["Point not found in sandbox collection."],
                        }
                    )
                    continue

                belongs_experiment = payload.get("experiment_id") == str(experiment.id)
                belongs_owner = payload.get("owner_id") == owner_id
                belongs_doc = payload.get("sandbox_document_id") == str(doc.id)
                fp_match = payload.get("config_fingerprint") == index_fingerprint_value
                source_present = bool(payload.get("source"))
                source_matches = payload.get("source") == doc.source
                provenance_present = bool(
                    payload.get("source")
                    and payload.get("title")
                    and payload.get("chunk_index") is not None
                )
                if not belongs_experiment:
                    notes.append("Chunk payload experiment_id mismatch.")
                if not belongs_owner:
                    notes.append("Chunk payload owner mismatch.")
                if not belongs_doc:
                    notes.append("Chunk payload document mismatch.")
                if not fp_match:
                    notes.append("Chunk payload index fingerprint mismatch.")
                if not source_present:
                    notes.append("Source metadata missing.")
                if not source_matches:
                    notes.append("Source metadata does not match sandbox document source.")
                if not provenance_present:
                    notes.append("Provenance metadata incomplete.")

                # applicability: no effective_date in sandbox; unresolved without metadata
                jurisdiction_status = "unresolved"
                if doc.jurisdiction and payload.get("jurisdiction"):
                    jurisdiction_status = (
                        "applicable"
                        if payload.get("jurisdiction") == doc.jurisdiction
                        else "not_applicable"
                    )
                elif doc.jurisdiction or payload.get("jurisdiction"):
                    jurisdiction_status = "unresolved"
                effective_status = "unresolved"
                if payload.get("effective_date") is None:
                    notes.append(
                        "Effective-date applicability unresolved (no effective_date metadata)."
                    )

                deterministic_pass = (
                    all(
                        [
                            belongs_experiment,
                            belongs_owner,
                            belongs_doc,
                            fp_match,
                            source_present,
                            source_matches,
                            provenance_present,
                        ]
                    )
                    and jurisdiction_status != "not_applicable"
                    and effective_status != "not_applicable"
                )

                results.append(
                    {
                        "point_id": point_id,
                        "chunk_id_present": True,
                        "belongs_to_experiment": belongs_experiment,
                        "belongs_to_owner": belongs_owner,
                        "belongs_to_document": belongs_doc,
                        "index_fingerprint_match": fp_match,
                        "source_present": source_present,
                        "source_matches_document": source_matches,
                        "provenance_present": provenance_present,
                        "jurisdiction_applicable": jurisdiction_status,
                        "effective_date_applicable": effective_status,
                        "deterministic_pass": deterministic_pass,
                        "semantic_support_status": "review_required",
                        "notes": notes,
                    }
                )

            passed = sum(1 for r in results if r["deterministic_pass"])
            finished = _now()
            run.status = "succeeded"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.result_summary = {
                "chunk_count": len(results),
                "passed_count": passed,
                "failed_count": len(results) - passed,
                "semantic_support_status": "review_required",
            }
            run.artifact_refs = {"validated_point_ids": target_point_ids}
            await self.session.commit()
            return {
                "experiment_id": experiment.id,
                "document_id": doc.id,
                "run_id": run.id,
                "index_fingerprint": index_fingerprint_value,
                "retrieval_run_id": retrieval_run_ref,
                "chunk_count": len(results),
                "passed_count": passed,
                "failed_count": len(results) - passed,
                "results": results,
                "summary": run.result_summary,
            }
        except AppError as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = exc.message[:4000]
            run.result_summary = {"error_code": exc.code}
            await self.session.commit()
            raise
        except Exception as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = str(exc)[:4000]
            run.result_summary = {"error": "sandbox_validation_failed"}
            await self.session.commit()
            raise AppError(
                "Sandbox validation failed.", code="sandbox_validation_failed", status_code=500
            ) from exc

    async def evaluate_retrieval(
        self,
        *,
        owner_id: str,
        experiment_id: uuid.UUID,
        document_id: uuid.UUID,
        index_fingerprint_value: str,
        strategy: str,
        top_k: int,
        dataset_name: str,
        queries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        from app.rag.evaluation import _mean, _ndcg_at_k, _precision_at_k, _reciprocal_rank

        experiment = await self._get_experiment_row(owner_id=owner_id, experiment_id=experiment_id)
        doc = await self.get_document(
            owner_id=owner_id, experiment_id=experiment_id, document_id=document_id
        )
        await self._require_successful_index(
            owner_id=owner_id,
            experiment_id=experiment.id,
            document_id=doc.id,
            index_fingerprint=index_fingerprint_value,
        )

        if not queries:
            raise AppError("Evaluation dataset is empty.", code="validation_error", status_code=400)

        dataset_payload = {
            "dataset_name": dataset_name,
            "index_fingerprint": index_fingerprint_value,
            "strategy": strategy,
            "top_k": top_k,
            "queries": queries,
        }
        dataset_hash = sha256_hex(canonical_validation_config(dataset_payload))
        metric_config = {
            "k": top_k,
            "metrics": ["recall_at_5", "recall_at_10", "precision_at_5", "mrr", "ndcg_at_5"],
        }
        fp = evaluation_fingerprint(
            retrieval_fingerprint=retrieval_fingerprint(
                index_fingerprint=index_fingerprint_value,
                strategy=strategy,
                filters={
                    "scope": "rag_sandbox",
                    "experiment_id": str(experiment.id),
                    "owner_id": owner_id,
                    "config_fingerprint": index_fingerprint_value,
                    "sandbox_document_id": str(doc.id),
                },
                top_k=top_k,
                rerank_enabled=(strategy == "hybrid_rerank"),
                reranker_model=getattr(self.reranker_provider, "model", None),
                candidate_limits={
                    "dense": self.settings.rag_dense_limit,
                    "lexical": self.settings.rag_lexical_limit,
                    "fusion": self.settings.rag_fusion_limit,
                    "rerank": self.settings.rag_rerank_limit,
                },
            ),
            dataset_sha256=dataset_hash,
            metric_config=metric_config,
        )

        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="evaluation",
            status="running",
            config={
                "dataset_name": dataset_name,
                "dataset_hash": dataset_hash,
                "strategy": strategy,
                "top_k": top_k,
                "index_fingerprint": index_fingerprint_value,
                "metric_config": metric_config,
            },
            config_fingerprint=fp,
            input_refs={"document_id": str(doc.id), "index_fingerprint": index_fingerprint_value},
            started_at=_now(),
        )
        self.session.add(run)
        await self.session.commit()
        await self.session.refresh(run)

        started = _now()
        try:
            per_query: list[dict[str, Any]] = []
            for q in queries:
                retrieval = await self._execute_retrieval(
                    experiment=experiment,
                    doc=doc,
                    index_fingerprint_value=index_fingerprint_value,
                    query=q["query"],
                    strategy=strategy,
                    top_k=top_k,
                )
                result_rows = retrieval["results"]
                relevant_point_ids = {str(x) for x in (q.get("relevant_point_ids") or [])}
                relevant_chunk_indexes = {int(x) for x in (q.get("relevant_chunk_indexes") or [])}
                judgments = []
                for row in result_rows:
                    pid = str(row.get("point_id"))
                    cidx = row.get("chunk_index")
                    is_relevant = pid in relevant_point_ids or (
                        cidx is not None and int(cidx) in relevant_chunk_indexes
                    )
                    judgments.append(bool(is_relevant))

                per_query.append(
                    {
                        "query_id": q["query_id"],
                        "query": q["query"],
                        "judgments": judgments,
                        "retrieved_point_ids": [r["point_id"] for r in result_rows],
                        "relevant_ranks": [i + 1 for i, j in enumerate(judgments) if j],
                        "recall_at_5": float(any(judgments[:5])),
                        "recall_at_10": float(any(judgments[:10])),
                        "precision_at_5": _precision_at_k(judgments, 5),
                        "mrr": _reciprocal_rank(judgments),
                        "ndcg_at_5": _ndcg_at_k(judgments, 5),
                        "diagnostics": retrieval["diagnostics"],
                    }
                )

            metrics = {
                "recall_at_5": round(_mean([r["recall_at_5"] for r in per_query]), 4),
                "recall_at_10": round(_mean([r["recall_at_10"] for r in per_query]), 4),
                "precision_at_5": round(_mean([r["precision_at_5"] for r in per_query]), 4),
                "mrr": round(_mean([r["mrr"] for r in per_query]), 4),
                "ndcg_at_5": round(_mean([r["ndcg_at_5"] for r in per_query]), 4),
            }
            finished = _now()
            run.status = "succeeded"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.result_summary = {
                "query_count": len(per_query),
                "dataset_hash": dataset_hash,
                "metrics": metrics,
            }
            run.artifact_refs = {"dataset_hash": dataset_hash}
            await self.session.commit()
            return {
                "experiment_id": experiment.id,
                "document_id": doc.id,
                "run_id": run.id,
                "index_fingerprint": index_fingerprint_value,
                "strategy": strategy,
                "top_k": top_k,
                "dataset_name": dataset_name,
                "dataset_hash": dataset_hash,
                "metrics": metrics,
                "per_query": per_query,
                "diagnostics": {
                    "query_count": len(per_query),
                    "metric_config": metric_config,
                    "dataset_hash": dataset_hash,
                    "ground_truth_supplied": True,
                    "synthetic_labels_generated": False,
                    "note": (
                        "Metrics measure retrieval quality against supplied labels, "
                        "not legal correctness."
                    ),
                },
            }
        except AppError as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = exc.message[:4000]
            run.result_summary = {"error_code": exc.code}
            await self.session.commit()
            raise
        except Exception as exc:
            finished = _now()
            run.status = "failed"
            run.finished_at = finished
            run.duration_ms = int((finished - started).total_seconds() * 1000)
            run.error_detail = str(exc)[:4000]
            run.result_summary = {"error": "sandbox_evaluation_failed"}
            await self.session.commit()
            raise AppError(
                "Sandbox evaluation failed.", code="sandbox_evaluation_failed", status_code=500
            ) from exc

    async def cleanup_experiment(
        self, *, owner_id: str, experiment_id: uuid.UUID
    ) -> dict[str, Any]:
        """Soft-delete a sandbox experiment.

        Preserves experiment metadata and append-only run history. Deletes only
        sandbox-scoped Qdrant points and this experiment's private storage dir.
        Idempotent and retryable; never reports complete deletion while resources remain.
        """
        experiment = await self.session.scalar(
            select(RagSandboxExperiment).where(
                RagSandboxExperiment.id == experiment_id,
                RagSandboxExperiment.owner_id == owner_id,
            )
        )
        if experiment is None:
            raise NotFoundError("RAG sandbox experiment not found.")

        # Sandbox storage layout: <rag_sandbox_storage_dir>/<experiment_id>/...
        root = await asyncio.to_thread(Path(self.settings.storage_dir).resolve)
        resolved = await asyncio.to_thread((root / str(experiment.id)).resolve)
        if root not in resolved.parents and resolved != root:
            raise AppError(
                "Refusing to delete storage outside sandbox root.",
                code="sandbox_cleanup_unsafe",
                status_code=500,
            )

        # Idempotent: already fully deleted.
        if (
            experiment.deletion_status == "deleted"
            and experiment.deleted_at is not None
            and not resolved.exists()
        ):
            return {
                "experiment_id": experiment.id,
                "deleted": True,
                "idempotent": True,
                "scope": "rag_sandbox",
                "collection": self.settings.qdrant_collection_name,
                "storage_deleted": True,
                "vectors_deleted": True,
                "run_history_preserved": True,
            }

        started_at = _now()
        run = RagSandboxRun(
            experiment_id=experiment.id,
            owner_id=owner_id,
            stage="deletion",
            status="running",
            config={"scope": "rag_sandbox", "experiment_id": str(experiment.id)},
            config_fingerprint=None,
            input_refs={"experiment_id": str(experiment.id)},
            started_at=started_at,
        )
        self.session.add(run)
        experiment.deletion_status = "delete_pending"
        experiment.deletion_error = None
        experiment.updated_at = _now()
        await self.session.commit()
        await self.session.refresh(run)

        vectors_deleted = False
        storage_deleted = False
        errors: list[str] = []
        try:
            store = self._vector_store_client()
            from qdrant_client.http import models as qm

            client = getattr(store, "_client", None) or getattr(store, "client", None)
            collection_name = getattr(store, "collection", None) or getattr(
                store, "collection_name", None
            )
            await client.delete(
                collection_name=collection_name,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(
                                key="scope", match=qm.MatchValue(value="rag_sandbox")
                            ),
                            qm.FieldCondition(key="owner_id", match=qm.MatchValue(value=owner_id)),
                            qm.FieldCondition(
                                key="experiment_id", match=qm.MatchValue(value=str(experiment.id))
                            ),
                        ]
                    )
                ),
                wait=True,
            )
            vectors_deleted = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"vectors:{exc}")

        try:
            if await asyncio.to_thread(resolved.exists):
                import shutil

                await asyncio.to_thread(shutil.rmtree, resolved)
            storage_deleted = not await asyncio.to_thread(resolved.exists)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"storage:{exc}")
            storage_deleted = not await asyncio.to_thread(resolved.exists)

        finished = _now()
        run.finished_at = finished
        run.duration_ms = int((finished - started_at).total_seconds() * 1000)
        if vectors_deleted and storage_deleted:
            experiment.deletion_status = "deleted"
            experiment.deleted_at = experiment.deleted_at or finished
            experiment.deletion_error = None
            run.status = "succeeded"
            run.result_summary = {
                "deleted": True,
                "vectors_deleted": True,
                "storage_deleted": True,
                "run_history_preserved": True,
            }
            experiment.updated_at = finished
            await self.session.commit()
            return {
                "experiment_id": experiment.id,
                "deleted": True,
                "idempotent": False,
                "scope": "rag_sandbox",
                "collection": self.settings.qdrant_collection_name,
                "storage_deleted": True,
                "vectors_deleted": True,
                "run_history_preserved": True,
                "deleted_at": experiment.deleted_at,
            }

        experiment.deletion_status = "delete_failed"
        experiment.deletion_error = "; ".join(errors)[:4000] or "cleanup_incomplete"
        run.status = "failed"
        run.error_detail = experiment.deletion_error
        run.result_summary = {
            "deleted": False,
            "vectors_deleted": vectors_deleted,
            "storage_deleted": storage_deleted,
            "run_history_preserved": True,
        }
        experiment.updated_at = finished
        await self.session.commit()
        raise AppError(
            "Sandbox experiment cleanup incomplete; retry is safe.",
            code="sandbox_cleanup_incomplete",
            status_code=409,
            details={
                "experiment_id": str(experiment.id),
                "vectors_deleted": vectors_deleted,
                "storage_deleted": storage_deleted,
                "run_history_preserved": True,
            },
        )
