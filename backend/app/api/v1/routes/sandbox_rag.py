"""RAG sandbox experiment API."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import ROLE_ADMIN, ROLE_AUDITOR, ROLE_CURATOR, require_any_role
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.sandbox_rag.schemas import (
    RagSandboxChunkPreviewRequest,
    RagSandboxChunkPreviewResponse,
    RagSandboxCompareRetrievalRequest,
    RagSandboxCompareRetrievalResponse,
    RagSandboxDocumentRead,
    RagSandboxEvaluationRequest,
    RagSandboxEvaluationResponse,
    RagSandboxExperimentCreate,
    RagSandboxExperimentRead,
    RagSandboxExperimentSummary,
    RagSandboxIndexRequest,
    RagSandboxIndexResponse,
    RagSandboxRetrievalRequest,
    RagSandboxRetrievalResponse,
    RagSandboxValidationRequest,
    RagSandboxValidationResponse,
)
from app.sandbox_rag.service import RagSandboxService

router = APIRouter(prefix="/sandbox/rag", tags=["rag-sandbox"])


def _service(session: AsyncSession, settings: Settings) -> RagSandboxService:
    return RagSandboxService(session, settings=settings)


@router.post(
    "/experiments",
    response_model=RagSandboxExperimentRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_experiment(
    payload: RagSandboxExperimentCreate,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    return await _service(session, settings).create_experiment(
        owner_id=principal.user_id, name=payload.name, description=payload.description
    )


@router.get("/experiments", response_model=list[RagSandboxExperimentSummary])
async def list_experiments(
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR, ROLE_AUDITOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    rows = await _service(session, settings).list_experiments(owner_id=principal.user_id)
    return [
        RagSandboxExperimentSummary(
            id=e.id,
            name=e.name,
            description=e.description,
            deleted_at=e.deleted_at,
            deletion_status=e.deletion_status,
            created_at=e.created_at,
            updated_at=e.updated_at,
            document_count=doc_count,
            run_count=run_count,
        )
        for e, doc_count, run_count in rows
    ]


@router.get("/experiments/{experiment_id}", response_model=RagSandboxExperimentRead)
async def get_experiment(
    experiment_id: uuid.UUID,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR, ROLE_AUDITOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    return await _service(session, settings).get_experiment(
        owner_id=principal.user_id, experiment_id=experiment_id
    )


@router.post(
    "/experiments/{experiment_id}/documents",
    response_model=RagSandboxDocumentRead,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    experiment_id: uuid.UUID,
    file: UploadFile = File(...),
    source: str | None = Form(None),
    domain: str | None = Form(None),
    document_type: str | None = Form(None),
    jurisdiction: str | None = Form(None),
    language: str | None = Form(None),
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    return await _service(session, settings).upload_document(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        file=file,
        source=source,
        domain=domain,
        document_type=document_type,
        jurisdiction=jurisdiction,
        language=language,
    )


@router.post(
    "/experiments/{experiment_id}/chunk-preview",
    response_model=RagSandboxChunkPreviewResponse,
)
async def chunk_preview(
    experiment_id: uuid.UUID,
    payload: RagSandboxChunkPreviewRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    return await _service(session, settings).chunk_preview(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        document_id=payload.document_id,
        chunk_config=payload.chunk_config,
    )


@router.post("/experiments/{experiment_id}/index", response_model=RagSandboxIndexResponse)
async def index_document(
    experiment_id: uuid.UUID,
    payload: RagSandboxIndexRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    from app.services.providers import get_embedding_provider_for_model

    service = RagSandboxService(
        session,
        settings=settings,
        embedding_provider=get_embedding_provider_for_model(payload.embedding_model),
        vector_store=None,
    )
    return await service.index_document(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        document_id=payload.document_id,
        chunk_config=payload.chunk_config,
    )


@router.post("/experiments/{experiment_id}/retrieve", response_model=RagSandboxRetrievalResponse)
async def retrieve_document(
    experiment_id: uuid.UUID,
    payload: RagSandboxRetrievalRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    from app.core.errors import AppError
    from app.services.providers import get_embedding_provider, get_reranker_provider_for_model

    reranker = None
    if payload.strategy == "hybrid_rerank":
        try:
            reranker = get_reranker_provider_for_model(payload.reranker_model)
        except AppError:
            reranker = None
    service = RagSandboxService(
        session,
        settings=settings,
        embedding_provider=get_embedding_provider(),
        reranker_provider=reranker,
        vector_store=None,
    )
    return await service.retrieve(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        document_id=payload.document_id,
        index_fingerprint_value=payload.index_fingerprint,
        query=payload.query,
        strategy=payload.strategy,
        top_k=payload.top_k,
    )


@router.post(
    "/experiments/{experiment_id}/compare-retrieval",
    response_model=RagSandboxCompareRetrievalResponse,
)
async def compare_retrieval(
    experiment_id: uuid.UUID,
    payload: RagSandboxCompareRetrievalRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    from app.core.errors import AppError
    from app.services.providers import get_embedding_provider, get_reranker_provider_for_model

    reranker = None
    if payload.include_rerank:
        try:
            reranker = get_reranker_provider_for_model(payload.reranker_model)
        except AppError:
            reranker = None
    service = RagSandboxService(
        session,
        settings=settings,
        embedding_provider=get_embedding_provider(),
        reranker_provider=reranker,
        vector_store=None,
    )
    strategies = ["dense", "bm25", "hybrid_rrf"] + (["hybrid_rerank"] if payload.include_rerank else [])
    runs = {}
    for strategy in strategies:
        runs[strategy] = await service.retrieve(
            owner_id=principal.user_id,
            experiment_id=experiment_id,
            document_id=payload.document_id,
            index_fingerprint_value=payload.index_fingerprint,
            query=payload.query,
            strategy=strategy,
            top_k=payload.top_k,
        )
    return {
        "experiment_id": experiment_id,
        "document_id": payload.document_id,
        "index_fingerprint": payload.index_fingerprint,
        "query": payload.query,
        "top_k": payload.top_k,
        "runs": runs,
    }


@router.get("/capabilities")
async def get_capabilities(
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR, ROLE_AUDITOR)),
    settings: Settings = Depends(get_settings),
):
    return {
        "embedding_models": settings.embedding_model_options,
        "default_embedding_model": settings.embedding_model,
        "reranker_models": settings.reranker_model_options,
        "default_reranker_model": settings.reranker_model,
        "retrieval_strategies": ["dense", "bm25", "hybrid_rrf", "hybrid_rerank"],
        "chunk_defaults": {"max_chars": 1200, "overlap_chars": 180},
        "limits": {
            "max_upload_size_bytes": settings.max_upload_size_bytes,
            "max_chunks_preview": settings.max_chunks_preview,
            "max_query_limit": settings.max_query_limit,
        },
        "storage": {
            "qdrant_collection": settings.qdrant_collection,
            "qdrant_url_configured": bool(settings.qdrant_url),
            "qdrant_dashboard_url": settings.qdrant_dashboard_target(),
        },
    }


@router.post("/experiments/{experiment_id}/validate", response_model=RagSandboxValidationResponse)
async def validate_document(
    experiment_id: uuid.UUID,
    payload: RagSandboxValidationRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    service = RagSandboxService(session, settings=settings, vector_store=None)
    return await service.validate_retrieval(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        document_id=payload.document_id,
        index_fingerprint_value=payload.index_fingerprint,
        retrieval_run_id=payload.retrieval_run_id,
        point_ids=payload.point_ids,
    )


@router.post("/experiments/{experiment_id}/evaluate", response_model=RagSandboxEvaluationResponse)
async def evaluate_document(
    experiment_id: uuid.UUID,
    payload: RagSandboxEvaluationRequest,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    from app.core.errors import AppError
    from app.services.providers import get_embedding_provider, get_reranker_provider

    reranker = None
    if payload.strategy == "hybrid_rerank":
        try:
            reranker = get_reranker_provider()
        except AppError:
            reranker = None
    service = RagSandboxService(
        session,
        settings=settings,
        embedding_provider=get_embedding_provider(),
        reranker_provider=reranker,
        vector_store=None,
    )
    return await service.evaluate_retrieval(
        owner_id=principal.user_id,
        experiment_id=experiment_id,
        document_id=payload.document_id,
        index_fingerprint_value=payload.index_fingerprint,
        strategy=payload.strategy,
        top_k=payload.top_k,
        dataset_name=payload.dataset_name,
        queries=[q.model_dump() for q in payload.queries],
    )


@router.delete("/experiments/{experiment_id}")
async def delete_experiment(
    experiment_id: uuid.UUID,
    principal=Depends(require_any_role(ROLE_ADMIN, ROLE_CURATOR)),
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db),
):
    return await _service(session, settings).cleanup_experiment(
        owner_id=principal.user_id, experiment_id=experiment_id
    )
