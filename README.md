# RAG Sandbox

A standalone RAG engineering workbench for optimizing retrieval quality with evidence you can inspect. It lets you run the same document through different **chunking settings, embedding models, and retrieval strategies** (dense, BM25, hybrid RRF, with/without reranker), then trace every run by fingerprint.

- **Chunking + embedding:** tune `max_chars`/overlap, preview chunks, and index with a selected embedding model; see chunk/index fingerprints, vector counts, and storage location.
- **Retrieval comparison:** run dense vs BM25 vs hybrid vs reranked side by side on the same query/index and inspect retrieved evidence and scores.
- **Validation + evaluation:** validate provenance/scope of retrieved points; evaluate against your labeled relevant chunks to measure **Recall** (how much relevant content was retrieved), **Precision@k** (how much of top-k is relevant), **MRR** (rank of first relevant result), and **nDCG@k** (relevance by rank position). Metrics measure retrieval quality, not legal/factual correctness.

## Stack

- Frontend: Next.js 15, React 19, TypeScript, Tailwind CSS
- Backend: FastAPI, SQLAlchemy async, Alembic, PostgreSQL
- Vector store: Qdrant with dense and sparse vectors
- Providers: Jina embeddings/reranking, optional OpenAI-compatible generation

## Run locally

```bash
cp .env.example .env
docker compose up --build
```

The app is available at `http://localhost:3000` and the API at `http://localhost:8000`.

Set `JINA_API_KEY` in `.env` for embedding/reranking. The dev identity header is `X-User-ID`; roles come only from server-side `DEV_*_USER_IDS` values. This is not production authentication.

## Backend checks

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/ruff check app tests
alembic upgrade head
```

## Frontend checks

```bash
cd frontend
npm ci
npm run typecheck
npm test
npm run lint
npm run build
```

## Architecture boundaries

- Sandbox artifacts are scoped by `scope=rag_sandbox`, `experiment_id`, `owner_id`, and `config_fingerprint`.
- The standalone app uses one independent Qdrant collection (`QDRANT_COLLECTION`) and does not depend on any other application collection.
- Uploaded document bytes remain in private local storage, never under a public/static path.
- Validation reports deterministic provenance checks only. It does not claim factual, legal, or semantic correctness.
- Evaluation requires caller-supplied relevance labels and refuses to report scores for missing or empty indexes.
