"""API v1 router assembly."""

from fastapi import APIRouter

from app.api.v1.routes import health, sandbox_rag

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(sandbox_rag.router)
