# RAG Sandbox Frontend

Next.js client for the standalone RAG Sandbox workbench. It uses the typed API client to drive experiments, document upload, chunk previews, indexing, retrieval, validation, evaluation, run history, and soft delete.

## Requirements

- Node.js 20+
- A running RAG Sandbox backend (default `http://localhost:8000`)

## Setup

```bash
npm install
cp ../.env.example .env.local
npm run dev
```

`NEXT_PUBLIC_API_URL` sets the backend base URL.

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start the dev server |
| `npm run build` | Production build |
| `npm start` | Serve the production build |
| `npm run lint` | ESLint |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | Vitest API-client tests |

## Development identity

The local app stores a development `X-User-ID` in `localStorage` under `rag-sandbox.devUserId`. Roles are assigned only by server-side `DEV_*_USER_IDS`; browser identity is not authentication. Production must put the API behind a trusted identity gateway.

## Trust boundaries

- Validation reports deterministic provenance checks only.
- Evaluation uses caller-supplied relevance labels.
- The UI does not claim factual, legal, or semantic correctness.
