"""Health and readiness endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter

from app.core.config import get_settings
from app.db.session import get_engine
from app.services.providers import get_embedding_provider, get_reranker_provider

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready() -> dict[str, object]:
    settings = get_settings()
    checks: list[dict[str, object]] = []

    db_ok = False
    db_detail = None
    try:
        async with get_engine().connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
        db_ok = True
    except Exception as exc:  # noqa: BLE001
        db_detail = str(exc)[:500]
    checks.append({"name": "database", "status": "ok" if db_ok else "error", "detail": db_detail})

    def _check(name: str, fn) -> dict[str, object]:
        try:
            fn()
            return {"name": name, "status": "ok", "detail": None}
        except Exception as exc:  # noqa: BLE001
            return {"name": name, "status": "not_configured", "detail": str(exc)[:300]}

    checks.append(await asyncio.to_thread(_check, "jina_embedding", get_embedding_provider))
    checks.append(await asyncio.to_thread(_check, "jina_reranker", get_reranker_provider))
    checks.append(
        {
            "name": "qdrant",
            "status": "ok" if settings.qdrant_url and settings.qdrant_api_key else "not_configured",
            "detail": None
            if settings.qdrant_url and settings.qdrant_api_key
            else "QDRANT_URL/QDRANT_API_KEY not configured",
        }
    )

    overall = "ready" if all(c["status"] == "ok" for c in checks) else "degraded"
    return {"status": overall, "checks": checks}
