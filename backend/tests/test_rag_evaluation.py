"""Tests for the retrieval evaluation dataset and metrics."""

from __future__ import annotations

import json
import math

import pytest

from app.rag.evaluation import (
    EvaluationQuery,
    RelevanceRule,
    evaluate_rankings,
    load_dataset,
    run_evaluation,
)
from app.rag.retrieval import KnowledgeRetrievalService, RetrievalCandidate
from tests.rag_helpers import FakeEmbeddingProvider, FakeVectorStore


def _candidate(chunk_id: str, source: str, text: str) -> RetrievalCandidate:
    return RetrievalCandidate(
        chunk_id=chunk_id,
        payload={"chunk_id": chunk_id, "source": source, "section": "Body", "text": text},
    )


def _query(query_id: str, source: str, term: str) -> EvaluationQuery:
    return EvaluationQuery(
        query_id=query_id,
        query=f"query {query_id}",
        category="test",
        filters=None,
        relevant=(RelevanceRule(source=source, terms_any=(term,)),),
    )


def test_versioned_dataset_has_required_query_coverage(tmp_path):
    dataset = tmp_path / "retrieval_queries.jsonl"
    categories = ("accuracy", "coverage", "rankings", "provenance")
    rows = [
        {
            "query_id": f"q{i}",
            "query": f"query {i}",
            "category": categories[i % len(categories)],
            "filters": None,
            "relevant": [{"source": f"source-{i}", "terms_any": [f"term-{i}"]}],
        }
        for i in range(20)
    ]
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    queries = load_dataset(dataset)

    assert len(queries) >= 20
    assert set(categories) <= {query.category for query in queries}
    assert len({query.query_id for query in queries}) == len(queries)
    assert all(query.relevant for query in queries)


def test_metrics_use_passage_relevance_rules():
    relevant = _candidate("relevant", "fcra.md", "maximum possible accuracy")
    irrelevant = _candidate("irrelevant", "fdcpa.md", "validation notice")
    queries = [
        _query("q1", "fcra.md", "accuracy"),
        _query("q2", "fcra.md", "accuracy"),
    ]
    rankings = {
        "dense": [
            [irrelevant, relevant],
            [irrelevant, irrelevant, relevant],
        ]
    }

    report = evaluate_rankings(queries, rankings)

    metrics = report["results"]["dense"]["metrics"]
    assert metrics["recall_at_5"] == 1.0
    assert metrics["recall_at_10"] == 1.0
    assert metrics["precision_at_5"] == pytest.approx(0.2)
    assert metrics["mrr"] == pytest.approx(round((1 / 2 + 1 / 3) / 2, 4))
    assert metrics["ndcg_at_5"] == pytest.approx(
        round(((1 / math.log2(3)) + (1 / math.log2(4))) / 2, 4)
    )
    rows = report["results"]["dense"]["per_query"]
    assert rows[0]["relevant_ranks"] == [2]
    assert rows[1]["relevant_ranks"] == [3]


def test_metrics_are_zero_when_no_relevant_passage_is_retrieved():
    queries = [_query("q1", "fcra.md", "accuracy")]
    rankings = {"lexical": [[_candidate("x", "fdcpa.md", "validation notice")]]}

    report = evaluate_rankings(queries, rankings)

    metrics = report["results"]["lexical"]["metrics"]
    assert metrics["recall_at_5"] == 0.0
    assert metrics["recall_at_10"] == 0.0
    assert metrics["precision_at_5"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["ndcg_at_5"] == 0.0


def test_metrics_reject_wrong_ranking_count():
    queries = [_query("q1", "fcra.md", "accuracy")]

    with pytest.raises(ValueError):
        evaluate_rankings(queries, {"dense": []})


async def test_live_evaluation_fails_instead_of_reporting_scores_for_an_empty_index():
    queries = [_query("q1", "fcra.md", "accuracy")]
    service = KnowledgeRetrievalService(
        FakeEmbeddingProvider(),
        None,
        FakeVectorStore(),
        rerank_enabled=False,
    )

    with pytest.raises(ValueError, match="Index a licensed knowledge corpus"):
        await run_evaluation(queries, service, strategies=("dense",))
