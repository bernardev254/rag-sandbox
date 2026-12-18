"""Application configuration.

All settings are environment-driven and intentionally explicit. Missing
integration settings raise ``ConfigurationError`` when a feature is used.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.errors import ConfigurationError

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = BACKEND_DIR.parent
ENV_FILES = (str(BACKEND_DIR / ".env"), str(REPO_DIR / ".env"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "RAG Sandbox"
    app_env: str = "development"
    debug: bool = False
    version: str = "0.1.0"
    log_level: str = "INFO"
    log_json: bool = True
    api_v1_prefix: str = "/api/v1"

    # CORS / frontend origin
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://rag_user:rag_password@localhost:5432/rag_sandbox"
    )

    # Development-only identity bridge (explicitly disabled by default in prod)
    dev_auth_enabled: bool = True
    auth_required: bool = False
    default_user_id: str = "local-admin"
    dev_admin_user_ids: str = "local-admin"
    dev_curator_user_ids: str = "local-curator"
    dev_auditor_user_ids: str = ""

    # Storage
    storage_dir: str = "storage/sandbox"
    max_upload_size_mb: int = 10
    max_documents_per_experiment: int = 25
    max_chunks_preview: int = 500
    max_query_limit: int = 20
    knowledge_embedding_batch_size: int = 64

    # Retrieval defaults
    rag_dense_limit: int = 20
    rag_lexical_limit: int = 20
    rag_fusion_limit: int = 30
    rag_rerank_limit: int = 20
    rag_rrf_k: int = 60
    rag_rerank_enabled: bool = True

    # Jina AI (embeddings + reranking)
    jina_api_key: str | None = None
    jina_base_url: str = "https://api.jina.ai/v1"
    embedding_model: str = "jina-embeddings-v3"
    reranker_model: str = "jina-reranker-v2-base-multilingual"
    available_embedding_models: str = "jina-embeddings-v3,jina-embeddings-v2-base-en"
    available_reranker_models: str = "jina-reranker-v2-base-multilingual,jina-reranker-v1-base-en"
    qdrant_dashboard_url: str | None = None

    # Qdrant
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "rag_sandbox"
    qdrant_dense_vector_name: str = "dense"
    qdrant_sparse_vector_name: str = "bm25"
    qdrant_bm25_model: str = "Qdrant/bm25"

    # Optional generation (OpenAI-compatible), not required for sandbox core
    generation_provider: str = "openai_compatible"
    generation_base_url: str | None = None
    generation_api_key: str | None = None
    generation_model: str | None = None
    generation_timeout_seconds: int = 60
    generation_max_tokens: int = 1024
    generation_temperature: float = 0.0

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @field_validator("cors_origins")
    @classmethod
    def strip_cors(cls, value: str) -> str:
        return value.strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() in {"production", "prod"}

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def missing_jina_settings(self) -> list[str]:
        required = {
            "JINA_API_KEY": self.jina_api_key,
            "EMBEDDING_MODEL": self.embedding_model,
            "RERANKER_MODEL": self.reranker_model,
        }
        return [name for name, value in required.items() if not value]

    def missing_qdrant_settings(self) -> list[str]:
        required = {
            "QDRANT_URL": self.qdrant_url,
            "QDRANT_API_KEY": self.qdrant_api_key,
        }
        return [name for name, value in required.items() if not value]

    def ensure_jina(self) -> None:
        missing = self.missing_jina_settings()
        if missing:
            raise ConfigurationError(
                "Jina is not configured. Missing required setting(s): " + ", ".join(missing),
                details={"missing": missing},
            )

    def ensure_qdrant(self) -> None:
        missing = self.missing_qdrant_settings()
        if missing:
            raise ConfigurationError(
                "Qdrant is not configured. Missing required setting(s): " + ", ".join(missing),
                details={"missing": missing},
            )

    @property
    def qdrant_collection_name(self) -> str:
        name = (self.qdrant_collection or "").strip()
        if not name:
            raise ConfigurationError(
                "Qdrant collection name is required.",
                code="qdrant_collection_invalid",
            )
        return name

    @property
    def embedding_model_options(self) -> list[str]:
        vals = [v.strip() for v in self.available_embedding_models.split(',') if v.strip()]
        if self.embedding_model and self.embedding_model not in vals:
            vals.insert(0, self.embedding_model)
        return vals or [self.embedding_model]

    @property
    def reranker_model_options(self) -> list[str]:
        vals = [v.strip() for v in self.available_reranker_models.split(',') if v.strip()]
        if self.reranker_model and self.reranker_model not in vals:
            vals.insert(0, self.reranker_model)
        return vals or [self.reranker_model]

    def qdrant_dashboard_target(self) -> str | None:
        if self.qdrant_dashboard_url:
            return self.qdrant_dashboard_url.rstrip('/') + '/dashboard'
        if self.qdrant_url:
            return self.qdrant_url.rstrip('/') + '/dashboard'
        return None


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
