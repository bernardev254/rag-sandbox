"""Admin knowledge management service (Task 009C).

Handles versioned knowledge documents, original-file storage, lifecycle
transitions, and audit logging. Retrieval publication policy is enforced
server-side in the RAG retrieval path.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.errors import ConflictError, NotFoundError
from app.models.knowledge import (
    AdminAuditLog,
    KnowledgeChunk,
    KnowledgeDocument,
    KnowledgeDocumentVersion,
    KnowledgeIngestionRun,
)
from app.rag.chunking import ChunkingConfig, chunk_document
from app.rag.storage import LocalKnowledgeStorage
from app.services.interfaces import EmbeddingProvider, VectorPoint, VectorStore


def _now() -> datetime:
    return datetime.now(UTC)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class KnowledgeAdminService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        storage: LocalKnowledgeStorage,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        chunking: ChunkingConfig | None = None,
    ) -> None:
        self.session = session
        self.storage = storage
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.chunking = chunking or ChunkingConfig()

    async def _audit(
        self,
        *,
        actor_user_id: str,
        action: str,
        target_type: str,
        target_id: str | None,
        event_metadata: dict | None = None,
    ) -> None:
        self.session.add(
            AdminAuditLog(
                actor_id=actor_user_id,
                action=action,
                target_type=target_type,
                target_id=target_id,
                event_metadata=event_metadata or {},
            )
        )

    async def list_documents(self) -> list[KnowledgeDocument]:
        result = await self.session.execute(
            select(KnowledgeDocument)
            .options(selectinload(KnowledgeDocument.versions))
            .order_by(KnowledgeDocument.created_at.desc(), KnowledgeDocument.id)
        )
        return list(result.scalars().unique().all())

    async def get_document(self, document_id: uuid.UUID) -> KnowledgeDocument:
        doc = await self.session.scalar(
            select(KnowledgeDocument)
            .options(selectinload(KnowledgeDocument.versions))
            .where(KnowledgeDocument.id == document_id)
        )
        if doc is None:
            raise NotFoundError("Knowledge document not found.")
        return doc

    async def create_document(
        self,
        *,
        actor_user_id: str,
        source: str,
        category: str = "legal_regulatory",
        description: str | None = None,
    ) -> KnowledgeDocument:
        existing = await self.session.scalar(
            select(KnowledgeDocument).where(KnowledgeDocument.source == source)
        )
        if existing is not None:
            raise ConflictError("A knowledge document with this source already exists.")
        doc = KnowledgeDocument(source=source, category=category, description=description)
        self.session.add(doc)
        await self.session.flush()
        await self._audit(
            actor_user_id=actor_user_id,
            action="knowledge_document.created",
            target_type="knowledge_document",
            target_id=str(doc.id),
            event_metadata={"source": source, "category": category},
        )
        await self.session.commit()
        await self.session.refresh(doc)
        return await self.get_document(doc.id)

    async def create_version(
        self,
        *,
        actor_user_id: str,
        document_id: uuid.UUID,
        filename: str,
        content_type: str | None,
        data: bytes,
        source_type: str,
        title: str,
        text: str,
        jurisdiction: str | None = None,
        source_url: str | None = None,
        license: str | None = None,
        effective_date=None,
        version_label: str | None = None,
        document_metadata: dict | None = None,
    ) -> KnowledgeDocumentVersion:
        doc = await self.get_document(document_id)
        latest = doc.versions[-1] if doc.versions else None
        version_number = (latest.version_number + 1) if latest else 1
        version_id = uuid.uuid4()
        storage_key = await self.storage.save_original(
            document_id=str(doc.id),
            version_id=str(version_id),
            filename=filename,
            data=data,
        )
        version = KnowledgeDocumentVersion(
            id=version_id,
            document_id=doc.id,
            version_number=version_number,
            source_type=source_type,
            title=title,
            text=text,
            content_sha256=_sha256(data),
            jurisdiction=jurisdiction,
            source_url=source_url,
            license=license,
            effective_date=effective_date,
            version_label=version_label,
            storage_key=storage_key,
            original_filename=Path(filename).name,
            content_type=content_type,
            file_size_bytes=len(data),
            document_metadata=document_metadata or {},
            lifecycle_status="uploaded",
            ingestion_status="pending",
            indexing_status="pending",
            retrieval_eligible=False,
            chunk_count=0,
            created_by=actor_user_id,
        )
        self.session.add(version)
        await self.session.flush()
        await self._audit(
            actor_user_id=actor_user_id,
            action="knowledge_document_version.created",
            target_type="knowledge_document_version",
            target_id=str(version.id),
            event_metadata={
                "document_id": str(doc.id),
                "version_number": version_number,
                "storage_key": storage_key,
            },
        )
        await self.session.commit()
        return version

    async def get_version(self, version_id: uuid.UUID) -> KnowledgeDocumentVersion:
        version = await self.session.scalar(
            select(KnowledgeDocumentVersion).where(KnowledgeDocumentVersion.id == version_id)
        )
        if version is None:
            raise NotFoundError("Knowledge document version not found.")
        return version

    async def publish_version(
        self, *, actor_user_id: str, version_id: uuid.UUID
    ) -> KnowledgeDocumentVersion:
        version = await self.get_version(version_id)
        doc = await self.get_document(version.document_id)
        if version.indexing_status != "indexed" or version.ingestion_status != "succeeded":
            raise ConflictError("Only successfully indexed versions can be published.")
        # Archive current published version for this document.
        previous_version: KnowledgeDocumentVersion | None = None
        if doc.current_published_version_id and doc.current_published_version_id != version.id:
            prev = await self.session.get(
                KnowledgeDocumentVersion, doc.current_published_version_id
            )
            if prev is not None and prev.lifecycle_status == "published":
                prev.lifecycle_status = "archived"
                prev.retrieval_eligible = False
                prev.archived_at = _now()
                previous_version = prev
        version.lifecycle_status = "published"
        version.retrieval_eligible = doc.category == "legal_regulatory"
        version.reviewed_by = version.reviewed_by or actor_user_id
        version.reviewed_at = version.reviewed_at or _now()
        version.published_by = actor_user_id
        version.published_at = _now()
        version.archived_at = None
        doc.current_published_version_id = version.id
        # Sync retrieval-policy payload for this version's points.
        if self.vector_store is not None:
            point_ids = [
                str(pid)
                for pid in await self.session.scalars(
                    select(KnowledgeChunk.point_id).where(KnowledgeChunk.version_id == version.id)
                )
            ]
            await self.vector_store.set_payload(
                point_ids,
                {
                    "category": doc.category,
                    "lifecycle_status": version.lifecycle_status,
                    "retrieval_eligible": version.retrieval_eligible,
                },
            )
            if previous_version is not None:
                prev_point_ids = [
                    str(pid)
                    for pid in await self.session.scalars(
                        select(KnowledgeChunk.point_id).where(
                            KnowledgeChunk.version_id == previous_version.id
                        )
                    )
                ]
                await self.vector_store.set_payload(
                    prev_point_ids,
                    {
                        "category": doc.category,
                        "lifecycle_status": previous_version.lifecycle_status,
                        "retrieval_eligible": previous_version.retrieval_eligible,
                    },
                )
        await self._audit(
            actor_user_id=actor_user_id,
            action="knowledge_document_version.published",
            target_type="knowledge_document_version",
            target_id=str(version.id),
            event_metadata={"document_id": str(doc.id), "category": doc.category},
        )
        await self.session.commit()
        await self.session.refresh(version)
        return version

    async def archive_version(
        self, *, actor_user_id: str, version_id: uuid.UUID
    ) -> KnowledgeDocumentVersion:
        version = await self.get_version(version_id)
        doc = await self.get_document(version.document_id)
        version.lifecycle_status = "archived"
        version.retrieval_eligible = False
        version.archived_at = _now()
        if doc.current_published_version_id == version.id:
            doc.current_published_version_id = None
        if self.vector_store is not None:
            point_ids = [
                str(pid)
                for pid in await self.session.scalars(
                    select(KnowledgeChunk.point_id).where(KnowledgeChunk.version_id == version.id)
                )
            ]
            await self.vector_store.set_payload(
                point_ids,
                {
                    "category": doc.category,
                    "lifecycle_status": version.lifecycle_status,
                    "retrieval_eligible": version.retrieval_eligible,
                },
            )
        await self._audit(
            actor_user_id=actor_user_id,
            action="knowledge_document_version.archived",
            target_type="knowledge_document_version",
            target_id=str(version.id),
            event_metadata={"document_id": str(doc.id)},
        )
        await self.session.commit()
        await self.session.refresh(version)
        return version

    async def record_ingestion_run(
        self,
        *,
        actor_user_id: str | None,
        document_id: uuid.UUID | None,
        version_id: uuid.UUID | None,
        status: str,
        action: str,
        error_detail: str | None = None,
        chunk_count: int = 0,
    ) -> KnowledgeIngestionRun:
        run = KnowledgeIngestionRun(
            document_id=document_id,
            version_id=version_id,
            actor_id=actor_user_id,
            action=action,
            status=status,
            chunk_count=chunk_count,
            error_detail=error_detail,
            started_at=_now(),
            finished_at=_now() if status in {"succeeded", "failed"} else None,
        )
        self.session.add(run)
        await self.session.flush()
        return run

    async def index_version(
        self,
        *,
        actor_user_id: str,
        version_id: uuid.UUID,
        force: bool = False,
    ) -> KnowledgeDocumentVersion:
        if self.embedding_provider is None or self.vector_store is None:
            raise ConflictError("Knowledge indexing providers are not configured.")
        version = await self.get_version(version_id)
        doc = await self.get_document(version.document_id)
        already_indexed = (
            version.indexing_status == "indexed" and version.ingestion_status == "succeeded"
        )
        if already_indexed and not force:
            return version

        # Replace this version's chunks/points only (never touch other versions).
        from sqlalchemy import delete

        from app.models.knowledge import KnowledgeChunk

        old_point_ids = [
            str(pid)
            for pid in await self.session.scalars(
                select(KnowledgeChunk.point_id).where(KnowledgeChunk.version_id == version.id)
            )
        ]
        await self.session.execute(
            delete(KnowledgeChunk).where(KnowledgeChunk.version_id == version.id)
        )

        chunks = chunk_document(
            version.text,
            source=doc.source,
            config=self.chunking,
            version_salt=str(version.version_number),
        )
        if not chunks:
            version.ingestion_status = "failed"
            version.indexing_status = "failed"
            version.error_detail = "Knowledge source produced no chunks."
            await self.record_ingestion_run(
                actor_user_id=actor_user_id,
                document_id=doc.id,
                version_id=version.id,
                status="failed",
                action="index",
                error_detail=version.error_detail,
            )
            await self.session.commit()
            raise ConflictError("Knowledge source produced no chunks.")

        texts = [chunk.embedding_text(version.title) for chunk in chunks]
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            vectors.extend(await self.embedding_provider.embed_documents(texts[i : i + 64]))
        if len(vectors) != len(chunks):
            raise ConflictError("Embedding provider returned unexpected vector count.")
        await self.vector_store.ensure_collection(len(vectors[0]))

        now = _now()
        rows: list[KnowledgeChunk] = []
        points: list[VectorPoint] = []
        from app.rag.service import page_number_from_section

        for chunk, vector in zip(chunks, vectors, strict=True):
            rows.append(
                KnowledgeChunk(
                    document_id=doc.id,
                    version_id=version.id,
                    chunk_index=chunk.index,
                    section=chunk.section,
                    text=chunk.text,
                    char_count=chunk.char_count,
                    point_id=chunk.point_id,
                    chunk_metadata={
                        "source": doc.source,
                        "source_type": version.source_type,
                        "title": version.title,
                        "page": page_number_from_section(chunk.section),
                    },
                )
            )
            effective_date = version.effective_date.isoformat() if version.effective_date else None
            points.append(
                VectorPoint(
                    id=str(chunk.point_id),
                    vector=vector,
                    sparse_text=chunk.embedding_text(version.title),
                    payload={
                        "document_id": str(doc.id),
                        "version_id": str(version.id),
                        "chunk_id": str(chunk.point_id),
                        "source": doc.source,
                        "source_type": version.source_type,
                        "category": doc.category,
                        "lifecycle_status": version.lifecycle_status,
                        "retrieval_eligible": version.retrieval_eligible,
                        "title": version.title,
                        "section": chunk.section,
                        "jurisdiction": version.jurisdiction,
                        "url": version.source_url,
                        "license": version.license,
                        "effective_date": effective_date,
                        "effective_date_ts": (
                            f"{effective_date}T00:00:00Z" if effective_date else None
                        ),
                        "page": page_number_from_section(chunk.section),
                        "chunk_index": chunk.index,
                        "text": chunk.text,
                    },
                )
            )
        self.session.add_all(rows)
        await self.session.flush()
        await self.vector_store.upsert(points)
        stale = sorted(set(old_point_ids) - {str(c.point_id) for c in chunks})
        await self.vector_store.delete_points(stale)

        version.chunk_count = len(chunks)
        version.indexed_at = now
        version.ingestion_status = "succeeded"
        version.indexing_status = "indexed"
        version.error_detail = None
        await self.record_ingestion_run(
            actor_user_id=actor_user_id,
            document_id=doc.id,
            version_id=version.id,
            status="succeeded",
            action="index",
            chunk_count=len(chunks),
        )
        await self._audit(
            actor_user_id=actor_user_id,
            action="knowledge_document_version.indexed",
            target_type="knowledge_document_version",
            target_id=str(version.id),
            event_metadata={"chunk_count": len(chunks), "points_deleted": len(stale)},
        )
        await self.session.commit()
        await self.session.refresh(version)
        return version
