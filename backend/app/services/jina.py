"""Jina AI adapters for embeddings and reranking.

Only the documented Jina ``/embeddings`` and ``/rerank`` endpoints are used.
Jina is treated strictly as an embedding + reranking provider; it is never used
for general-purpose text generation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from app.core.errors import ConfigurationError, ServiceUnavailableError
from app.services.interfaces import RerankResult


class JinaEmbeddingProvider:
    """EmbeddingProvider backed by the Jina AI embeddings API."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.jina.ai/v1",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError(
                "JINA_API_KEY is required to use Jina embeddings. "
                "Configure it in the environment (see .env.example).",
                details={"missing": ["JINA_API_KEY"]},
            )
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=self._timeout,
            )
        return self._client

    async def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {"model": self.model, "input": list(texts)}
        try:
            response = await self._get_client().post("/embeddings", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(
                f"Jina embeddings request failed: {exc}", code="jina_embeddings_failed"
            ) from exc

        data = response.json().get("data", [])
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in ordered]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text])
        if not vectors:
            raise ServiceUnavailableError(
                "Jina returned no embedding for the query.", code="jina_empty_embedding"
            )
        return vectors[0]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class JinaRerankerProvider:
    """RerankerProvider backed by the Jina AI reranker API."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.jina.ai/v1",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError(
                "JINA_API_KEY is required to use the Jina reranker. "
                "Configure it in the environment (see .env.example).",
                details={"missing": ["JINA_API_KEY"]},
            )
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=self._timeout,
            )
        return self._client

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        if not documents:
            return []

        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
        }
        if top_n is not None:
            payload["top_n"] = top_n

        try:
            response = await self._get_client().post("/rerank", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(
                f"Jina rerank request failed: {exc}", code="jina_rerank_failed"
            ) from exc

        results = []
        for item in response.json().get("results", []):
            document = item.get("document")
            text = document.get("text") if isinstance(document, dict) else document
            results.append(
                RerankResult(
                    index=item["index"],
                    score=float(item["relevance_score"]),
                    document=text,
                )
            )
        return results

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
