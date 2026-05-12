# Milestone 2 — Agentic Patterns Knowledge Base

Drops into the existing Milestone 1 FastAPI project. Adds:

- a global Pattern KB seeded from `Agentic AI Design Patterns.pdf`
- a hybrid retriever (BM25 + Chroma vectors) with reciprocal-rank fusion
- multi-query transformation: the user query is rewritten into N variants by
  the LLM, fanned out, and merged
- one router file (`app/api/patterns.py`) with all CRUD + bulk + search endpoints

## Files Added

```
app/
├── api/
│   └── patterns.py                       # new router
├── models/
│   └── pattern.py                        # Pattern table
├── schemas/
│   └── pattern.py                        # Pydantic schemas
├── services/
│   ├── pattern_service.py                # CRUD + bulk + search + seed
│   ├── pattern_vectorstore.py            # Chroma `patterns` collection
│   └── pattern_retriever.py              # BM25 + EnsembleRetriever + MultiQuery
├── parsers/
│   └── agentic_patterns_pdf.py           # PDF → ParsedPattern list
├── startup/
│   └── pattern_seed.py                   # lifespan hook
└── patterns/
    └── seed_pdf/
        └── Agentic AI Design Patterns.pdf  # ← drop the file here
```

## Wiring Into `main.py`

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api import auth, documents, health, patterns      # ← add patterns
from app.db.session import init_db
from app.startup.pattern_seed import seed_patterns_on_startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await seed_patterns_on_startup()                       # ← seed at boot
    yield


app = FastAPI(lifespan=lifespan, title="AI Agent Factory")
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(patterns.router)                        # ← register routes
```

## New Dependencies

Append to `requirements.txt`:

```
langchain==0.3.3
langchain-openai==0.2.2
langchain-community==0.3.2
langchain-chroma==0.1.4
rank-bm25==0.2.2
pypdf==5.0.1
```

## Environment Variables

Add to `.env`:

```
OPENAI_API_KEY=sk-...
OPENAI_EMBED_MODEL=text-embedding-3-small
OPENAI_MODEL=gpt-5.5
CHROMA_DIR=./data/chroma
PATTERNS_PDF_PATH=./app/patterns/seed_pdf/Agentic AI Design Patterns.pdf
```

## Database Migration

The `Pattern` model is auto-created if your `init_db()` calls
`Base.metadata.create_all`. For Alembic, generate a migration:

```bash
alembic revision --autogenerate -m "add patterns table"
alembic upgrade head
```

## Endpoints

| Method | Path                  | Body                                            | Notes |
|-------:|-----------------------|-------------------------------------------------|-------|
| POST   | `/patterns`           | `PatternCreate`                                 | Upserts by `name` |
| POST   | `/patterns/bulk`      | `{ "patterns": [PatternCreate, ...] }`          | Upserts each |
| GET    | `/patterns`           | —                                               | List all |
| GET    | `/patterns/{id}`      | —                                               | Fetch one |
| PATCH  | `/patterns/{id}`      | `PatternUpdate`                                 | Partial update |
| DELETE | `/patterns/{id}`      | —                                               | Removes from DB and Chroma |
| POST   | `/patterns/search`    | `{ "query": "...", "tags": [...], "top_k": 8, "use_multiquery": true }` | Hybrid retrieval |

All endpoints require `Authorization: Bearer <jwt>`.

## How the Hybrid Search Works

```
       user query
            │
            ▼
   MultiQueryRetriever      (LLM rewrites query → 3-4 variants)
            │
            ▼  one call per variant, results merged
   EnsembleRetriever         (RRF, 0.5 / 0.5 weights)
        ┌───┴───┐
        ▼       ▼
     BM25     Chroma         (lexical + semantic in parallel)
```

- **BM25** is rebuilt on each search call from a DB snapshot — keeps the
  index fresh after CRUD writes without a persistent on-disk side store.
- **Chroma** is the persistent vector store; upserts happen inside
  `PatternService` on every create/update.
- **Tag filtering** applies *before* retrieval (cheap DB filter), so the
  retrievers only see the candidate subset.
- **Multi-query** is opt-out via `"use_multiquery": false` for callers
  that need low latency.

## Idempotency Guarantees

- **Seeding**: `seed_from_pdf_if_empty` checks the table first and exits if
  populated. Safe to call on every boot.
- **Single create**: `POST /patterns` with an existing `name` updates the
  existing row and re-embeds it (returns 201 either way — same payload).
- **Bulk**: each item follows the upsert-by-name rule; response splits the
  count into `inserted` vs `updated`.
- **Delete**: removes both the SQL row and the Chroma entry; calling twice
  is a no-op (404 on the second).

## Minimal Smoke Test

```bash
# Login (Milestone 1 endpoint)
TOK=$(curl -s -X POST localhost:8000/auth/login -d '...' | jq -r .access_token)

# Verify seeding happened
curl -s -H "Authorization: Bearer $TOK" localhost:8000/patterns | jq 'length'

# Search
curl -s -X POST localhost:8000/patterns/search \
  -H "Authorization: Bearer $TOK" \
  -H "Content-Type: application/json" \
  -d '{"query":"agent that uses tools and reasons step by step","top_k":5}' | jq
```

Expected: the top hit for that query should be **ReAct**.
