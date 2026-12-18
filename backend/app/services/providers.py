"""Lazy provider factories for the standalone RAG Sandbox."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.interfaces import (
    EmbeddingProvider,
    GenerationProvider,
    RerankerProvider,
    VectorStore,
)
from app.services.jina import JinaEmbeddingProvider, JinaRerankerProvider
from app.services.openai_compatible import OpenAICompatibleGenerationProvider
from app.services.sandbox_qdrant import get_sandbox_vector_store


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    settings.ensure_jina()
    return JinaEmbeddingProvider(
        api_key=settings.jina_api_key,
        model=settings.embedding_model,
        base_url=settings.jina_base_url,
    )


def get_embedding_provider_for_model(model: str | None = None) -> EmbeddingProvider:
    settings = get_settings()
    settings.ensure_jina()
    resolved = (model or settings.embedding_model).strip()
    allowed = set(settings.embedding_model_options)
    if resolved not in allowed:
        from app.core.errors import ConfigurationError
        raise ConfigurationError(
            f"Embedding model '{resolved}' is not allowed for this sandbox.",
            details={"allowed_models": settings.embedding_model_options},
        )
    if resolved == settings.embedding_model:
        return get_embedding_provider()
    return JinaEmbeddingProvider(
        api_key=settings.jina_api_key,
        model=resolved,
        base_url=settings.jina_base_url,
    )


@lru_cache
def get_reranker_provider() -> RerankerProvider:
    return get_reranker_provider_for_model(None)


def get_reranker_provider_for_model(model: str | None = None) -> RerankerProvider:
    settings = get_settings()
    settings.ensure_jina()
    resolved = (model or settings.reranker_model).strip()
    allowed = set(settings.reranker_model_options)
    if resolved not in allowed:
        from app.core.errors import ConfigurationError
        raise ConfigurationError(
            f"Reranker model '{resolved}' is not allowed for this sandbox.",
            details={"allowed_models": settings.reranker_model_options},
        )
    return JinaRerankerProvider(
        api_key=settings.jina_api_key,
        model=resolved,
        base_url=settings.jina_base_url,
    )


@lru_cache
def get_vector_store() -> VectorStore:
    return get_sandbox_vector_store()


@lru_cache
def get_generation_provider_cached() -> GenerationProvider:
    settings = get_settings()
    if not all(
        [settings.generation_base_url, settings.generation_api_key, settings.generation_model]
    ):
        from app.core.errors import ConfigurationError

        raise ConfigurationError(
            "Generation provider is not configured. Set GENERATION_BASE_URL, "
            "GENERATION_API_KEY, and GENERATION_MODEL.",
            details={"provider": settings.generation_provider},
        )
    return OpenAICompatibleGenerationProvider(
        base_url=settings.generation_base_url,
        api_key=settings.generation_api_key,
        model=settings.generation_model,
        timeout_seconds=settings.generation_timeout_seconds,
        max_tokens=settings.generation_max_tokens,
        temperature=settings.generation_temperature,
    )


def clear_provider_cache() -> None:
    get_embedding_provider.cache_clear()
    get_reranker_provider.cache_clear()
    get_vector_store.cache_clear()
    get_generation_provider_cached.cache_clear()
