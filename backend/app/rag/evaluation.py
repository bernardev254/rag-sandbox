"""Retrieval evaluation dataset loader, metrics, and CLI.

Default test runs use hermetic fakes. This module is for explicitly running the
four retrieval strategies against a configured Jina + Qdrant knowledge index.
It never fabricates scores: if the live index is unavailable, it exits with an
error instead of reporting metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from app.core.config import get_settings
from app.core.errors import AppError
from app.rag.retrieval import KnowledgeRetrievalService, RetrievalCandidate
from app.services.interfaces import SearchFilter
from app.services.providers import (
    clear_provider_cache,
    get_embedding_provider,
    get_reranker_provider,
    get_vector_store,
)

Strategy = Literal["dense", "lexical", "hybrid_rrf", "hybrid_rerank"]
STRATEGIES: tuple[Strategy, ...] = ("dense", "lexical", "hybrid_rrf", "hybrid_rerank")


@dataclass(frozen=True)
class RelevanceRule:
    source: str
    terms_any: tuple[str, ...] = ()

    def matches(self, candidate: RetrievalCandidate) -> bool:
        if str(candidate.payload.get("source") or "") != self.source:
            return False
        if not self.terms_any:
            return True
        haystack = (
            f"{candidate.payload.get('section') or ''}\n{candidate.payload.get('text') or ''}"
        ).casefold()
        return any(term.casefold() in haystack for term in self.terms_any)


@dataclass(frozen=True)
class EvaluationQuery:
    query_id: str
    query: str
    category: str
    filters: SearchFilter | None
    relevant: tuple[RelevanceRule, ...]

    def judgment(self, candidate: RetrievalCandidate) -> bool:
        return any(rule.matches(candidate) for rule in self.relevant)


def load_dataset(path: Path) -> list[EvaluationQuery]:
    queries: list[EvaluationQuery] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc

        query_id = str(item.get("query_id") or "").strip()
        query = str(item.get("query") or "").strip()
        if not query_id or not query:
            raise ValueError(f"Missing query_id or query in {path}:{line_number}")
        if query_id in seen:
            raise ValueError(f"Duplicate query_id '{query_id}' in {path}:{line_number}")
        seen.add(query_id)

        relevant = _parse_relevance(item.get("relevant"), path, line_number)
        queries.append(
            EvaluationQuery(
                query_id=query_id,
                query=query,
                category=str(item.get("category") or "uncategorized"),
                filters=_parse_filters(item.get("filters"), path, line_number),
                relevant=relevant,
            )
        )

    if not queries:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return queries


def _parse_relevance(raw: Any, path: Path, line_number: int) -> tuple[RelevanceRule, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Missing non-empty 'relevant' list in {path}:{line_number}")
    rules = []
    for entry in raw:
        if not isinstance(entry, dict) or not entry.get("source"):
            raise ValueError(f"Each relevance rule needs a source in {path}:{line_number}")
        terms = entry.get("terms_any") or []
        if not isinstance(terms, list):
            raise ValueError(f"'terms_any' must be a list in {path}:{line_number}")
        rules.append(
            RelevanceRule(
                source=str(entry["source"]),
                terms_any=tuple(str(term) for term in terms if str(term).strip()),
            )
        )
    return tuple(rules)


def _parse_filters(raw: Any, path: Path, line_number: int) -> SearchFilter | None:
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"'filters' must be an object in {path}:{line_number}")
    try:
        return SearchFilter(
            jurisdiction=_optional_str(raw.get("jurisdiction")),
            source_type=_optional_str(raw.get("source_type")),
            source=_optional_str(raw.get("source")),
            document_id=_optional_str(raw.get("document_id")),
            effective_date_from=_optional_date(raw.get("effective_date_from")),
            effective_date_to=_optional_date(raw.get("effective_date_to")),
        )
    except ValueError as exc:
        raise ValueError(f"Invalid filters in {path}:{line_number}: {exc}") from exc


def _optional_str(value: Any) -> str | None:
    return str(value) if value else None


def _optional_date(value: Any) -> date | None:
    return date.fromisoformat(str(value)) if value else None


async def run_evaluation(
    queries: list[EvaluationQuery],
    service: KnowledgeRetrievalService,
    *,
    strategies: tuple[Strategy, ...] = STRATEGIES,
    max_k: int = 10,
) -> dict[str, Any]:
    rankings: dict[Strategy, list[list[RetrievalCandidate]]] = {
        strategy: [] for strategy in strategies
    }
    degraded_rerank_queries = 0

    for query in queries:
        if "dense" in rankings:
            rankings["dense"].append(
                await service.dense_search(query.query, limit=max_k, filters=query.filters)
            )
        if "lexical" in rankings:
            rankings["lexical"].append(
                await service.lexical_search(query.query, limit=max_k, filters=query.filters)
            )
        if "hybrid_rrf" in rankings:
            rankings["hybrid_rrf"].append(
                (
                    await service.search(
                        query.query,
                        limit=max_k,
                        filters=query.filters,
                        rerank=False,
                    )
                ).candidates
            )
        if "hybrid_rerank" in rankings:
            outcome = await service.search(
                query.query,
                limit=max_k,
                filters=query.filters,
                rerank=True,
            )
            if outcome.diagnostics.degraded:
                degraded_rerank_queries += 1
            rankings["hybrid_rerank"].append(outcome.candidates)

    if not any(candidates for ranked_lists in rankings.values() for candidates in ranked_lists):
        raise ValueError(
            "No retrieval candidates were returned. Index a licensed knowledge corpus "
            "before running retrieval evaluation."
        )

    report = evaluate_rankings(queries, rankings)
    report["retrieval"] = {
        "degraded_rerank_queries": degraded_rerank_queries,
        "query_count": len(queries),
        "max_k": max_k,
        "strategies": list(strategies),
    }
    return report


def evaluate_rankings(
    queries: list[EvaluationQuery],
    rankings: dict[str, list[list[RetrievalCandidate]]],
    *,
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, Any]:
    if not queries:
        raise ValueError("At least one evaluation query is required")
    if sorted(ks) != list(ks) or min(ks) < 1:
        raise ValueError("ks must be positive and ascending")

    report: dict[str, Any] = {"query_count": len(queries), "results": {}}
    for strategy, ranked_lists in rankings.items():
        if len(ranked_lists) != len(queries):
            raise ValueError(
                f"Strategy '{strategy}' returned {len(ranked_lists)} rankings "
                f"for {len(queries)} queries"
            )

        rows = []
        for query, ranked in zip(queries, ranked_lists, strict=True):
            judgments = [query.judgment(candidate) for candidate in ranked]
            row: dict[str, Any] = {
                "query_id": query.query_id,
                "category": query.category,
                "relevant_ranks": [
                    rank for rank, relevant in enumerate(judgments, start=1) if relevant
                ],
                "precision_at_5": _precision_at_k(judgments, 5),
                "mrr": _reciprocal_rank(judgments),
                "ndcg_at_5": _ndcg_at_k(judgments, 5),
            }
            for k in ks:
                row[f"recall_at_{k}"] = float(any(judgments[:k]))
            rows.append(row)

        metrics = {
            "recall_at_5": round(_mean([row["recall_at_5"] for row in rows]), 4),
            "recall_at_10": round(_mean([row["recall_at_10"] for row in rows]), 4),
            "precision_at_5": round(_mean([row["precision_at_5"] for row in rows]), 4),
            "mrr": round(_mean([row["mrr"] for row in rows]), 4),
            "ndcg_at_5": round(_mean([row["ndcg_at_5"] for row in rows]), 4),
        }
        report["results"][strategy] = {"metrics": metrics, "per_query": rows}

    report["notes"] = (
        "Recall@k is query-level binary recall: a query counts as recalled when at "
        "least one judged-relevant passage appears in the top k. Precision@5, MRR, "
        "and nDCG@5 use the same passage-level relevance rules."
    )
    return report


def _precision_at_k(judgments: list[bool], k: int) -> float:
    return sum(1 for relevant in judgments[:k] if relevant) / k


def _reciprocal_rank(judgments: list[bool]) -> float:
    for rank, relevant in enumerate(judgments, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(judgments: list[bool], k: int) -> float:
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, relevant in enumerate(judgments[:k], start=1)
        if relevant
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate legal-knowledge retrieval.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("../knowledge/evaluation/retrieval_queries.jsonl"),
        help="JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
        help="Retrieval strategies to compare.",
    )
    parser.add_argument("--max-k", type=int, default=10, help="Candidate depth per query.")
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    return parser


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = load_dataset(args.dataset)
    embedding_provider = get_embedding_provider()
    reranker_provider = get_reranker_provider() if "hybrid_rerank" in args.strategies else None
    vector_store = get_vector_store()
    settings = get_settings()
    service = KnowledgeRetrievalService(
        embedding_provider,
        reranker_provider,
        vector_store,
        dense_limit=settings.rag_dense_limit,
        lexical_limit=settings.rag_lexical_limit,
        fusion_limit=settings.rag_fusion_limit,
        rerank_limit=settings.rag_rerank_limit,
        rrf_k=settings.rag_rrf_k,
        rerank_enabled=settings.rag_rerank_enabled,
    )
    try:
        return await run_evaluation(
            dataset,
            service,
            strategies=tuple(args.strategies),
            max_k=args.max_k,
        )
    finally:
        await embedding_provider.aclose()
        if reranker_provider is not None:
            await reranker_provider.aclose()
        await vector_store.aclose()
        clear_provider_cache()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.max_k < 1:
        print(
            json.dumps({"error": {"code": "invalid_argument", "message": "max-k must be positive"}})
        )
        return 2

    try:
        report = asyncio.run(_run(args))
    except AppError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": exc.message}}, indent=2))
        return 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": {"code": "evaluation_failed", "message": str(exc)}}, indent=2))
        return 2

    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
