# rag-document-assistant

An AI document assistant with retrieval-augmented generation (RAG): upload
documents, search them semantically with pgvector, and get answers grounded in
your own files from a local LLM. No OpenAI key, no paid services — embeddings
run locally with sentence-transformers and generation runs locally with
Ollama.

Built by [Aashish Pokhrel](https://github.com/aashishpokhrel27) as a portfolio
project. Day 1 is the working scaffold; the milestone plan below lays out the
coming days.

## What it does

1. **Register / log in** with JWT auth.
2. **Upload documents** (`.txt`, `.md`, `.pdf`). A Celery worker chunks each
   document and embeds the chunks with a local sentence-transformers model.
3. **Ask a question** (`POST /query`). The query is embedded locally and the
   most similar chunks are returned from Postgres + pgvector, with the source
   document and a similarity score for each chunk.
4. **Browse it all** in the React frontend: backend status, login, upload,
   document list, and semantic search.

Generation (a `/ask` endpoint that turns retrieved chunks into a written
answer with Ollama) is **not** wired on Day 1. It is Milestone 4 below, and
there is deliberately no fake generation endpoint in the meantime.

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
       | chunks (vector)  |     +------------------+    | generation,      |
       +------------------+                             | not wired Day 1  |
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
| POST | `/documents/upload` | JWT | Upload a `.txt`, `.md`, or `.pdf` file |
| GET | `/documents` | JWT | List your documents and their status |
| GET | `/documents/{id}` | JWT | One document |
| POST | `/query` | JWT | Semantic search; body `{"query": "...", "top_k": 5}` |

## Milestone plan

1. **Day 1 — Scaffolding (this PR).** Compose stack, FastAPI skeleton, JWT
   auth, upload + chunk + embed pipeline, pgvector retrieval, React shell, CI.
2. **Ingestion hardening.** DOCX support, better PDF extraction, file-size
   limits, retry + reprocess for failed documents.
3. **Retrieval quality.** Tune chunk size/overlap, add a similarity
   threshold, per-document filtering, and a small golden Q&A set to measure
   recall.
4. **Generation with Ollama.** `POST /ask`: retrieve top chunks, prompt a
   local model (llama3.2) with them, return a grounded answer with citations.
5. **Auth hardening.** Refresh tokens, password rules, per-user rate limits.
6. **Frontend.** Chat-style ask UI with cited sources, upload progress,
   document detail view.
7. **Evaluation.** Scripted eval over the golden set: retrieval recall and
   answer faithfulness, run in CI.
8. **Observability.** Structured logging, request IDs, a `/metrics` endpoint.
9. **Migrations and tests.** Alembic migrations, broader test coverage
   (retrieval against a test Postgres, worker task tests).
10. **Deployment.** Production compose file, docs, and a demo walkthrough.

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
