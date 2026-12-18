"""Retrieval-augmented generation.

Implemented: corpus loading, deterministic chunking, PostgreSQL persistence,
Jina/Qdrant indexing (``app.rag.cli``), hybrid dense + BM25 retrieval with RRF,
Jina reranking, and retrieval evaluation. Answer generation is deferred to the
grounded-investigation workflow; see ``docs/rag-pipeline.md``.
"""
