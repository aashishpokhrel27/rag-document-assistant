# rag-document-assistant

An AI document assistant with retrieval-augmented generation (RAG): upload
documents, search them semantically with pgvector, and get answers grounded in
your own files from a local LLM. No OpenAI key, no paid services — embeddings
run locally with sentence-transformers and generation runs locally with
Ollama.

Built by [Aashish Pokhrel](https://github.com/aashishpokhrel27) as a portfolio
project. Day 1 is the working scaffold, Day 2 hardens ingestion, Day 3
adds an MCP server so agentic clients can search the same documents, and
Day 4 adds LangChain retrieval orchestration with a grounded `/ask`
endpoint; the milestone plan below lays out the coming days.

## What it does

1. **Register / log in** with JWT auth.
2. **Upload documents** (`.txt`, `.md`, `.pdf`, `.docx`; up to 10 MB by
   default). A Celery worker chunks each document and embeds the chunks
   with a local sentence-transformers model. A failed document is retried
   automatically (up to 3 attempts with backoff) and can be reprocessed
   from the UI or the API.
3. **Ask a question** (`POST /query`). The query is embedded locally and the
   most similar chunks are returned from Postgres + pgvector, with the source
   document and a similarity score for each chunk.
4. **Get a grounded answer** (`POST /ask`). A LangChain retrieval chain
   (same pgvector search, same local embeddings) passes the top chunks to a
   local Ollama model, which answers only from that context and cites its
   sources. Needs the `ollama` compose profile running.
5. **Browse it all** in the React frontend: backend status, login, upload,
   document list, and semantic search.
5. **Let an agent search, too.** The MCP server (`python -m app.mcp_server`)
   exposes the same retrieval as Model Context Protocol tools
   (`search_documents`, `list_documents`, `get_document_chunks`), so Claude
   Desktop or any MCP client can search your documents. See
   [MCP server](#mcp-server) below.

Generation (a `/ask` endpoint that turns retrieved chunks into a written
answer with Ollama) is **not** wired on Day 1. It is Milestone 4 below, and
there is deliberately no fake generation endpoint in the meantime. Day 4
wires it through a LangChain retrieval chain.

## Architecture

```
                    +------------------+
                    |  React + Vite    |
                    |  frontend :5173  |
                    +--------+---------+
                             | HTTP (REST + JWT)
                             v
                    +------------------+        +------------------+
                    |  FastAPI backend |        |  Celery worker   |
                    |  :8000           +------->|  chunk + embed   |
                    |  /health /auth   | Redis  |  (tasks.py)      |
                    |  /documents      | queue  +--------+---------+
                    |  /query          |                 |
                    +--------+---------+                 |
                             |                            |
                +------------+-------------+              |
                |                          |              |
                v                          v              v
       +------------------+     +------------------+    +------------------+
       | Postgres +       |     | Redis :6379      |    | Ollama :11434    |
       | pgvector :5432   |     | broker + result  |    | (optional        |
       | users, documents |     | backend          |    |  profile)        |
       | chunks (vector)  |     +------------------+    | generation via   |
       +------------------+                             | /ask (Day 4)     |
              ^                                          +------------------+
              | MCP tools (search, list, chunks)
              |
       +------------------+
       | MCP server       |
       | :8001 (profile  |
       | mcp) or stdio    |
       +------------------+
```

## Tech stack

| Layer | Choice |
| --- | --- |
| Backend | Python 3.12, FastAPI, SQLAlchemy 2.0, Pydantic |
| Database | Postgres 16 + pgvector (`pgvector/pgvector:0.8.7-pg16`) |
| Embeddings | sentence-transformers, `all-MiniLM-L6-v2` (384 dims, local) |
| Background jobs | Celery + Redis 7 |
| Auth | JWT (python-jose), bcrypt password hashing |
| Frontend | React 18 + Vite 6 + TypeScript |
| Generation | Ollama (local LLM, optional compose profile) |
| MCP | Model Context Protocol SDK (`mcp`), stdio + streamable HTTP |
| Retrieval orchestration | LangChain (`langchain-core` + `langchain-ollama`), LCEL chain over the app's own pgvector search |
| Infra | Docker Compose, GitHub Actions CI |

## How to run locally

Prerequisites: Docker and Docker Compose v2.

```bash
cp .env.example .env   # then set a real JWT_SECRET
docker compose up --build
```

- Frontend: http://localhost:5173
- Backend API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

The default `up` starts Postgres, Redis, the backend, the Celery worker, and
the frontend. Ollama is **not** started by default. To start it as well:

```bash
docker compose --profile ollama up -d
docker exec -it rag-document-assistant-ollama-1 ollama pull llama3.2
```

Models are pulled separately on purpose: the image ships with no model, so
nothing downloads a multi-gigabyte model unless you ask for one.

Notes:

- The first backend build installs PyTorch (CPU) for sentence-transformers;
  give it a few minutes.
- The first embedding run downloads the `all-MiniLM-L6-v2` model (~90 MB)
  into the Hugging Face cache inside the worker container.
- `JWT_SECRET` defaults to a dev-only value. Set a long random secret in
  `.env` before any real use.

### Running without Docker

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload   # needs Postgres + Redis running

# Worker (second terminal)
celery -A app.tasks.celery_app worker --loglevel=info

# Frontend
cd frontend
npm install
npm run dev
```

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| GET | `/health` | — | Service status |
| POST | `/auth/register` | — | Create a user (`username`, `email`, `password`) |
| POST | `/auth/login` | — | Log in, returns a JWT access token |
| GET | `/auth/me` | JWT | Current user |
| POST | `/documents/upload` | JWT | Upload a `.txt`, `.md`, `.pdf`, or `.docx` file (max 10 MB by default) |
| GET | `/documents` | JWT | List your documents and their status |
| GET | `/documents/{id}` | JWT | One document |
| POST | `/documents/{id}/reprocess` | JWT | Retry a failed or pending document |
| POST | `/query` | JWT | Semantic search; body `{"query": "...", "top_k": 5}` |
| POST | `/ask` | JWT | Grounded answer from a local Ollama model; body `{"question": "...", "top_k": 5}`; 503 when Ollama is not running |

## MCP server

The same retrieval is exposed as Model Context Protocol tools, so an
agentic client can search your documents directly instead of calling the
REST API. The server is `backend/app/mcp_server.py` (MCP Python SDK,
`mcp` 2.x) and reuses the exact pgvector search the `/query` endpoint
uses — no separate index, no separate auth model.

| Tool | What it does |
| --- | --- |
| `search_documents(query, top_k=5)` | Semantic search over your chunks; returns document, chunk index, content, and a similarity score. |
| `list_documents()` | Your documents with processing status (`pending`, `processing`, `done`, `failed`). |
| `get_document_chunks(document_id, limit=10)` | One document's metadata plus its chunks in order, for reading it whole. |

### Auth

Every tool call runs as one user, resolved from a login JWT: an
`Authorization: Bearer <token>` header on the request when the client
sends one (HTTP transport), otherwise the `MCP_TOKEN` environment
variable (stdio mode and the compose service). A missing, expired, or
invalid token makes every tool return an error instead of searching
another user's documents. Mint a long-lived (30-day) token with:

```bash
cd backend
python -m app.mcp_server --make-token   # prompts for username + password
```

### Running it

Stdio (for Claude Desktop and the MCP Inspector — the server is spawned
as a subprocess):

```json
{
  "mcpServers": {
    "rag-document-assistant": {
      "command": "/path/to/backend/.venv/bin/python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/path/to/rag-document-assistant/backend",
      "env": {
        "DATABASE_URL": "postgresql+psycopg://rag:rag@localhost:5432/rag",
        "MCP_TOKEN": "<token from --make-token>"
      }
    }
  }
}
```

Streamable HTTP (for clients that connect over the network):

```bash
docker compose --profile mcp up -d   # serves on http://localhost:8001/mcp
# or, outside Docker:
cd backend
python -m app.mcp_server --transport streamable-http --port 8001
```

The compose `mcp` service needs `MCP_TOKEN` in `.env` (see
`.env.example`); a client may instead send its own `Authorization`
header per request.

## LangChain retrieval

Day 4 adds a LangChain retrieval layer on top of the same pgvector store
and the same local embeddings — no second index, no hosted models.

- **`PgVectorRetriever`** (`backend/app/langchain_retrieval.py`) is a
  LangChain `BaseRetriever` that wraps the app's own `search_chunks`, so a
  chain sees exactly the same per-user chunks `POST /query` returns.
- **`POST /ask`** (`backend/app/ask.py`) runs an LCEL chain — retrieve,
  grounded prompt, local Ollama chat model — and returns the answer with
  the source chunks it was grounded in. The prompt instructs the model to
  answer only from the retrieved context, cite each claim by filename
  (e.g. `[report.pdf]`), and say so plainly when the context does not
  contain the answer.
- **Embeddings stay on the app's own path**: the retriever embeds queries
  with `app.embeddings.embed_query` (sentence-transformers,
  `all-MiniLM-L6-v2`, the same model that embedded the chunks), so no
  `langchain-huggingface` wrapper — and no second model load — is needed.
  LangChain was chosen over LlamaIndex because the app already owns its
  retrieval and embeddings; LCEL wraps those pieces, while LlamaIndex
  would want its own index over the same documents.
- **Ollama is lazily imported**: `langchain_ollama` builds a default
  client at import time, which reads proxy environment variables and can
  fail in sandboxed environments, so `ChatOllama` is imported inside
  `get_default_llm()` and the rest of the app imports fine without a
  local LLM. If Ollama is not running, `/ask` answers 503 with
  instructions instead of a connection error.

```bash
docker compose --profile ollama up -d
docker exec -it rag-document-assistant-ollama-1 ollama pull llama3.2
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "How did revenue do in Q3?", "top_k": 5}'
```

## Milestone plan

1. **Day 1 — Scaffolding (this PR).** Compose stack, FastAPI skeleton, JWT
   auth, upload + chunk + embed pipeline, pgvector retrieval, React shell, CI.
2. **Day 2 — Ingestion hardening (this PR).** DOCX support, better PDF
   extraction (layout mode, encrypted-PDF handling, clear error for
   scanned PDFs), file-size limits, retry + reprocess for failed documents.
3. **Retrieval quality.** Tune chunk size/overlap, add a similarity
   threshold, per-document filtering, and a small golden Q&A set to measure
   recall.
4. **Generation with Ollama (Day 4, this PR).** `POST /ask`: retrieve top
   chunks, prompt a local model (llama3.2) with them, return a grounded
   answer with citations. Delivered as a LangChain retrieval chain (see
   the LangChain section); also the skill-gap milestone for
   LangChain/LlamaIndex, asked for by the Armstrong World Industries ML
   Engineer posting.
5. **Auth hardening.** Refresh tokens, password rules, per-user rate limits.
6. **Frontend.** Chat-style ask UI with cited sources, upload progress,
   document detail view.
7. **Evaluation.** Scripted eval over the golden set: retrieval recall and
   answer faithfulness, run in CI.
8. **Observability.** Structured logging, request IDs, a `/metrics` endpoint.
9. **Migrations and tests.** Alembic migrations, broader test coverage
   (retrieval against a test Postgres, worker task tests).
10. **Deployment.** Production compose file, docs, and a demo walkthrough.
11. **MCP server (Day 3, this PR).** Retrieval as MCP tools
    (`search_documents`, `list_documents`, `get_document_chunks`) over
    stdio and streamable HTTP, authenticated per user with a login JWT.
    Built as a skill-gap milestone: MCP / agentic orchestration was asked
    for by the Motive GTM AI Engineer and Cisco NextGen AI Search postings.
12. **LangChain retrieval (Day 4, this PR).** `PgVectorRetriever` wraps
    the app's pgvector search as a LangChain `BaseRetriever`; an LCEL
    chain (retrieve -> grounded prompt -> local Ollama) powers
    `POST /ask`, returning the answer with its source chunks. Built as a
    skill-gap milestone: LangChain / LlamaIndex was asked for by the
    Armstrong World Industries ML Engineer posting.

## What Day 1 includes

- `docker-compose.yml` — Postgres + pgvector, Redis, backend, Celery worker,
  frontend; Ollama behind the `ollama` profile.
- `backend/` — FastAPI app with `/health`, JWT register/login, document
  upload, pgvector similarity search, and a Celery task that chunks and
  embeds uploads. Every module is real, importable code; no placeholders.
- `frontend/` — React + Vite + TypeScript shell: backend-status indicator,
  login/register, upload, document list, and semantic search, all calling
  real API endpoints.
- `.github/workflows/ci.yml` — backend ruff + pytest, frontend `npm ci` +
  `npm run build`, on push and PR.

## What Day 2 adds

- **DOCX support** — `.docx` uploads are extracted in document order,
  paragraphs and tables, via `python-docx`.
- **Better PDF extraction** — layout-mode extraction with `pypdf`, an
  empty-password attempt for encrypted PDFs, whitespace normalisation, and
  a clear error when a PDF has no text layer (scanned/image-only PDFs).
- **File-size limits** — uploads are capped at `MAX_UPLOAD_SIZE_MB`
  (default 10 MB), enforced while streaming to disk; oversized uploads get
  HTTP 413 and no partial file is kept.
- **Retry + reprocess** — a failed processing attempt is retried up to 3
  times with exponential backoff before the document is marked `failed`.
  `POST /documents/{id}/reprocess` clears stale chunks and re-enqueues a
  failed or pending document; the frontend shows a Retry button on failed
  documents. The document's `attempts` count is visible in the API.

## What Day 3 adds

- **MCP server** — `backend/app/mcp_server.py` exposes retrieval as three
  MCP tools (`search_documents`, `list_documents`,
  `get_document_chunks`) using the MCP Python SDK (`mcp` 2.x,
  `MCPServer`), reusing the same `search_chunks` pgvector search as
  `POST /query` so the tools and the API can never drift apart.
- **Two transports** — stdio by default (`python -m app.mcp_server`) for
  Claude Desktop and the MCP Inspector, and streamable HTTP
  (`--transport streamable-http`, port 8001) for network clients. The
  compose file gains an `mcp` service behind the `mcp` profile.
- **Per-user auth** — every tool call runs as the user behind a login
  JWT, taken from the request's `Authorization` header when present and
  otherwise from `MCP_TOKEN`. No token means every tool errors instead of
  serving the wrong user's documents. `python -m app.mcp_server
  --make-token` mints a 30-day token after a password check.
- **Tests** — `backend/tests/test_mcp_server.py` covers token resolution
  (valid, missing, bad, expired, unknown user), per-user scoping of the
  list/chunks/search helpers, `top_k` / `limit` clamping, tool
  registration (the injected `Context` never leaks into the tool schema),
  and in-process `call_tool` calls with and without a token.

## What Day 4 adds

- **LangChain retriever** — `backend/app/langchain_retrieval.py` adds
  `PgVectorRetriever`, a LangChain `BaseRetriever` wrapping the app's own
  `search_chunks` pgvector search (same store, same local embeddings,
  same per-user scoping), so LangChain chains and the REST API can never
  drift apart.
- **`POST /ask`** — `backend/app/ask.py` runs an LCEL retrieval chain
  (retrieve -> grounded prompt -> local Ollama chat model, temperature 0)
  and returns the answer with the source chunks it was grounded in. The
  prompt requires citations by filename and an honest "not in the
  context" instead of a guess. This also completes milestone 4
  (generation with Ollama).
- **Ollama stays optional** — `langchain_ollama` is imported lazily, so
  the app boots without a local LLM; when Ollama is down, `/ask` answers
  503 with start-up instructions instead of a connection error.
- **Tests** — `backend/tests/test_langchain_retrieval.py` covers the
  retriever mapping (content + metadata), per-user scoping, `top_k`
  passing, session closing, the chain prompt (context, filename labels,
  question), `answer_question` sources, the `/ask` endpoint (answer +
  sources, per-user scoping, `top_k` clamping to 20, 401 without auth,
  422 on an empty question), and the 503 path when Ollama is unreachable.

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest tests -v
ruff check backend
```

```bash
cd frontend
npm ci
npm run build
```

## License

MIT — see [LICENSE](LICENSE).
