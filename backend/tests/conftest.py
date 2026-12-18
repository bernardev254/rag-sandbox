"""Shared test fixtures.

These clear the settings/engine/provider caches between tests so environment
overrides applied with ``monkeypatch`` take effect deterministically.
"""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

from app.core.config import reset_settings
from app.db.session import reset_engine
from app.services.providers import clear_provider_cache


@pytest.fixture(autouse=True)
def clean_cached_state():
    reset_settings()
    reset_engine()
    clear_provider_cache()
    yield
    reset_settings()
    reset_engine()
    clear_provider_cache()


@pytest.fixture(autouse=True)
def isolate_external_integrations(request, monkeypatch):
    """Prevent developer `.env` credentials from leaking into unit tests.

    Opt-in integration tests read the real environment, so they are excluded
    from this isolation.
    """
    if request.node.get_closest_marker("integration") is not None:
        return
    for variable in (
        "JINA_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "GENERATION_BASE_URL",
        "GENERATION_API_KEY",
        "GENERATION_MODEL",
    ):
        monkeypatch.setenv(variable, "")


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setenv("LOG_JSON", "false")
    reset_settings()
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest_asyncio.fixture
async def api(monkeypatch, tmp_path):
    """Async HTTP client backed by a fresh SQLite database and upload dir."""
    monkeypatch.setenv("LOG_JSON", "false")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")

    from app.db.session import dispose_engine, get_engine
    from app.main import create_app
    from app.models import Base

    reset_settings()
    application = create_app()
    engine = get_engine()
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        client.app = application
        yield client

    await dispose_engine()
