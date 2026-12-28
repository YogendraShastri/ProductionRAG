# Novo RAG Assistant

An agentic Retrieval-Augmented Generation (RAG) assistant for Novo banking and credit card
products. It answers questions from a document knowledge base, remembers each conversation,
and applies guardrails on input and output.

- **Agent orchestration:** LangGraph state machine
- **Models:** through a LiteLLM gateway (Gemini 2.5 Flash primary, Claude Haiku 5.5 fallback)
- **Embeddings and vector search:** Gemini `gemini-embedding-2` (3072 dims) and Qdrant
- **Guardrails:** NVIDIA NeMo Guardrails
- **Storage:** Postgres (chat history), Redis Stack (semantic cache)
- **Observability:** Pydantic Logfire and LangSmith
- **Interfaces:** FastAPI backend and Streamlit chat UI

---

## Table of contents

1. [Architecture](#architecture)
2. [Components](#components)
3. [Flows](#flows)
4. [Installation](#installation)
5. [Running](#running)
6. [Configuration reference](#configuration-reference)
7. [API reference](#api-reference)
8. [Testing](#testing)
9. [Deployment](#deployment)
10. [Repository layout](#repository-layout)
11. [Known limitations](#known-limitations)

---

## Architecture

The system has five layers. Users reach the Streamlit UI, which calls the FastAPI backend. The
backend runs a LangGraph agent. The agent uses the LiteLLM gateway for model calls, Qdrant for
retrieval, Redis for the semantic cache, and Postgres for chat state.

```mermaid
flowchart LR
    subgraph Client
        U[User browser]
    end

    subgraph App["App (FastAPI + LangGraph)"]
        UI[Streamlit UI<br/>ui/app_ui.py]
        API[FastAPI<br/>app/main.py]
        G[Agent graph<br/>app/agents/graph.py]
        NEMO[NeMo Guardrails<br/>app/guardrails.py]
    end

    subgraph Gateway
        LLM[LiteLLM proxy<br/>deploy/litellm/config.yaml]
        GEM[(Gemini 2.5 Flash)]
        CLA[(Claude Haiku 5.5)]
    end

    subgraph Data
        GE[(Gemini embeddings<br/>gemini-embedding-2)]
        QD[(Qdrant<br/>vector store)]
        RD[(Redis Stack<br/>semantic cache)]
        PG[(Postgres<br/>chat history)]
    end

    subgraph Obs[Observability]
        LF[Logfire]
        LS[LangSmith]
    end

    U --> UI -->|HTTP + X-API-Key| API --> G
    G --> NEMO
    G -->|OpenAI protocol| LLM
    LLM --> GEM
    LLM -.fallback.-> CLA
    G -->|query and chunk embeddings| GE
    G -->|vector search| QD
    G --> RD
    G --> PG
    API --> LF
    G --> LS
```

**Design decisions**

- **One gateway for all model calls.** The app speaks the OpenAI protocol to the LiteLLM proxy and
  never holds provider keys. Routing, retries, fallback, and virtual keys live in one config file.
- **Graph-based agent.** Each step is a node with a visible plan entry, so the UI can show what the
  agent did and each step can be traced.
- **Fail-closed guardrails, fail-open cache.** If a guardrail call fails, the request fails. If the
  cache fails, the request runs the normal path.
- **Grounded answers.** A technical answer must be supported by the retrieved text, or the assistant
  says it could not find the answer.

---

## Components

### Backend API (`app/main.py`)

FastAPI app. Validates settings at startup, checks the `X-API-Key` header on data routes, and
exposes `/query`, `/history/{thread_id}`, `/graph`, `/health`. Configures logging and tracing through
`app/observability.py`.

### Agent graph (`app/agents/`)

LangGraph `StateGraph` over the `AgentState` model (`state.py`).

| Node | File | Purpose |
|---|---|---|
| `input_guard` | `nodes/input_guard.py` | Runs input rails. A blocked message ends the run with the refusal. |
| `cache_lookup` | `nodes/cache.py` | Semantic cache lookup for first-turn questions. A hit ends the run. |
| `planner` | `nodes/planner.py` | Decides `CONVERSATIONAL` (answer from history) or a search query. |
| `retriever` | `nodes/retriever.py` | Vector search (15 candidates), then FlashRank reranking to the top 5. |
| `responder` | `nodes/responder.py` | Writes the answer. Checks grounding for technical answers, then runs output rails. |
| `cache_store` | `nodes/cache.py` | Stores a grounded technical answer for reuse. |

`checkpointer.py` stores conversation state per `thread_id`. It uses Postgres when
`CHAT_DATABASE_URL` is set and in-memory storage otherwise.

### LLM gateway (`app/llm.py`, `deploy/litellm/config.yaml`, `docker-compose.yml`)

- `app/llm.py` returns one `ChatOpenAI` client pointed at the gateway. The model is the alias
  `novo-chat`, and `max_retries=0` because the proxy retries.
- `deploy/litellm/config.yaml` maps `novo-chat` to `gemini/gemini-2.5-flash`. The fallback
  `novo-chat-backup` is `anthropic/claude-haiku-5-5`. It sets retry and cooldown rules and enables
  the virtual-key database.
- The proxy runs as a container with its own Postgres, bound to `127.0.0.1:4010`.

### Guardrails (`app/guardrails.py`, `guardrails/`)

NeMo Guardrails with the gateway model as its LLM. The rails:

| Rail | Stage | Implementation |
|---|---|---|
| Content safety | input, output | NeMo self-check, custom prompt (`guardrails/prompts.yml`) |
| Jailbreak protection | input | same self-check prompt |
| Topic control | input | same self-check prompt: Novo products, banking, greetings only |
| PII detection | input (block), output (mask) | regex plus Luhn check (`guardrails/actions.py`, `rails.co`) |
| Knowledge base grounding | technical answers | yes/no judge against retrieved chunks (`is_grounded`) |
| Agentic security | n/a | the graph has no tools or agent actions |

Judge verdicts are read from the last `yes`/`no` in the reply, and an unclear reply counts as
blocked.

NeMo's LLM client is bound to one event loop, so `app/guardrails.py` runs all rail calls on one
background loop.

### Retrieval (`app/services/retrieval/`)

- `qdrant_service.py` embeds the query and runs a top-15 cosine search over the collection.
- `ranking_service.py` reranks the candidates with FlashRank (a local ONNX cross-encoder) and keeps
  the top 5. If reranking fails, the original order is used.

### Semantic cache (`app/cache/semantic_cache.py`)

Redis Stack vector index. A hit needs both:

1. cosine similarity at or above `SEMANTIC_CACHE_THRESHOLD` (default 0.92), and
2. the same content words after stopword removal, so "Novo **Gold** card" does not match
   "Novo **Platinum** card".

Entries are namespaced by embedding model, dimension, chat model, and `CACHE_VERSION`. Only
first-turn, grounded, non-refusal technical answers are cached. Entries expire after
`SEMANTIC_CACHE_TTL_S` (default 24 hours).

### Ingestion (`app/ingestion/`)

A pipeline from files to Qdrant:

- **Loaders** (`loaders/`), chosen by file extension:
  - PDF: PyPDF. If any page has no text, the whole file is re-parsed with Docling (OCR and layout).
  - HTML: BeautifulSoup.
  - `.txt`, `.md`, `.csv`: plain text.
  - `.docx`, `.pptx`, `.xlsx`: Docling, which keeps headings and tables as Markdown.
- **Chunking** (`chunking/`): recursive splitter, 1500 characters with 300 overlap. Chunk IDs are
  deterministic UUIDs, so re-ingesting a file updates its points.
- **Embedding** (`embedding/embed_chunks.py`): Gemini `gemini-embedding-2` in batches of 32, with
  task prefixes (`title: … | text: …` for documents, `task: search result | query: …` for queries).
- **Store** (`vector_store/qdrant_store.py`): upserts the new points, then deletes older points with
  the same `source` but a different `doc_id`. Creates the collection and payload indexes on first run.
- **Manifest** (`.ingest_manifest.json`): records mtime and size per file, so re-runs skip unchanged
  files.

### UI (`ui/app_ui.py`)

Streamlit chat. Each browser tab uses a UUID thread, kept in the URL (`?thread=`), so a refresh
restores the conversation. "Clear History & Memory" starts a new thread.

### Observability (`app/observability.py`)

- **Logfire:** spans for each node and ingestion stage. Sends data only when `LOGFIRE_TOKEN` is set.
- **LangSmith:** LangChain traces when `LANGSMITH_API_KEY` is set. Export is done here, not left to
  `load_dotenv()` order.

---

## Flows

### Query flow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI /query
    participant G as LangGraph agent
    participant NG as Guardrails
    participant C as Semantic cache
    participant P as Planner / Responder (LLM)
    participant Q as Qdrant
    participant R as FlashRank

    User->>UI: question
    UI->>API: POST /query {q, thread_id} + X-API-Key
    API->>G: invoke(state, thread_id)
    G->>NG: input rails on the question
    alt blocked (jailbreak, off-topic, PII, content)
        NG-->>G: refusal
        G-->>API: answer = refusal
    else allowed
        G->>C: lookup (first turn only)
        alt cache hit
            C-->>G: stored answer, sources
        else miss
            G->>P: planner: CONVERSATIONAL or search query
            alt CONVERSATIONAL
                P-->>G: answer from history (responder)
            else technical
                G->>Q: embed query, top-15 search
                Q-->>G: candidates
                G->>R: rerank, keep top 5
                R-->>G: context chunks
                G->>P: responder: answer from context
                P-->>G: draft answer
                G->>G: grounding check
                G->>NG: output rails (mask PII, content safety)
                NG-->>G: final answer
                G->>C: store grounded answer
            end
        end
        G-->>API: answer, plan, sources
    end
    API-->>UI: JSON response
    UI-->>User: rendered answer and steps
```

### Ingestion flow

```mermaid
flowchart LR
    F[Files in a folder] --> D{Supported<br/>extension?}
    D -- no --> S1[Listed as unsupported]
    D -- yes --> M{Changed since<br/>manifest?}
    M -- no --> S2[Skipped]
    M -- yes --> L[Loader<br/>PyPDF / BeautifulSoup /<br/>Docling]
    L --> CH[Chunk<br/>1500 / 300 overlap]
    CH --> E[Embed<br/>gemini-embedding-2<br/>batches of 32]
    E --> UP[Upsert to Qdrant]
    UP --> DEL[Delete older versions<br/>of the same source]
    DEL --> MF[Update manifest]
```

---

## Installation

### Prerequisites

| Tool | Version | Why |
|---|---|---|
| Python | 3.13 | `requires-python` and the Docker images |
| uv | recent | creates the venv and installs pinned packages |
| Docker Desktop | recent | runs the LiteLLM gateway, Postgres, and Redis Stack |
| Qdrant Cloud cluster | — | external vector store (endpoint and API key) |
| Gemini API key | — | embeddings for ingestion and queries |
| Anthropic API key | — | fallback chat model, used by the proxy |

### 1. Clone and create the environment

```bash
git clone <repo-url> PRODUCTION_RAG
cd PRODUCTION_RAG

uv venv --python 3.13 venv
uv pip install --python venv/bin/python -r requirements.txt
uv pip install --python venv/bin/python streamlit==1.69.0   # the UI; pinned as in Dockerfile.ui
uv pip install --python venv/bin/python pytest              # optional, for the test suite
```

`requirements.txt` is the source for the API image and the local API install. Streamlit is kept
out of it, as in the API image, and pinned in `Dockerfile.ui`. A clean install of `requirements.txt`
has been checked to import the full app, including NeMo Guardrails and the graph.

### 2. Create the environment file

```bash
cp .env.example .env
```

Fill in at least:

| Variable | Where it comes from |
|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | your Qdrant Cloud cluster |
| `GEMINI_API_KEY` | Google AI Studio (embeddings; also the proxy's backup chat model) |
| `ANTHROPIC_API_KEY` | Anthropic console (the proxy's fallback chat model) |
| `LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `LITELLM_DB_PASSWORD` | generate locally (see below) |
| `CHAT_DB_PASSWORD` | generate locally (chat history database) |

Generate the local secrets:

```bash
echo "LITELLM_MASTER_KEY=sk-$(openssl rand -hex 24)"
echo "LITELLM_SALT_KEY=$(openssl rand -hex 32)"
echo "LITELLM_DB_PASSWORD=$(openssl rand -hex 24)"
echo "CHAT_DB_PASSWORD=$(openssl rand -hex 24)"
```

Do not commit `.env`. `.gitignore` and `.dockerignore` already exclude it.

### 3. Start the infrastructure

```bash
docker compose up -d postgres chat_db litellm redis
docker compose ps        # all services should show "healthy"
```

| Service | Host address | Purpose |
|---|---|---|
| `litellm` | `127.0.0.1:4010` | model gateway |
| `chat_db` | `127.0.0.1:5433` | chat history (Postgres) |
| `redis` | `127.0.0.1:6379` | semantic cache (Redis Stack) |
| `postgres` | internal | gateway database (not exposed) |

### 4. Create the app's gateway key

The app authenticates to the gateway with a virtual key, which the proxy creates. Load the master
key, then request a key that can use both model aliases:

```bash
MK=$(grep '^LITELLM_MASTER_KEY=' .env | cut -d= -f2-)
curl -s http://127.0.0.1:4010/key/generate \
  -H "Authorization: Bearer $MK" -H "Content-Type: application/json" \
  -d '{"key_alias":"novo-rag-app","models":["novo-chat","novo-chat-backup"]}'
```

Copy the `key` value from the response into `LITELLM_API_KEY` in `.env`. Do not print it into shared
logs.

For local runs, set these in `.env`:

```dotenv
LITELLM_BASE_URL=http://localhost:4010/v1
CHAT_DATABASE_URL=postgresql://rag:<CHAT_DB_PASSWORD>@localhost:5433/rag
REDIS_URL=redis://localhost:6379
```

### 5. Smoke test the gateway

```bash
PYTHONPATH=. venv/bin/python scripts/check_llm_gateway.py
# OK in 1.2s, reply: 'pong'
```

A 402 error means a provider account is out of credit. The proxy falls back to the backup model
when it can.

---

## Running

### Ingest documents

Ingestion runs from the command line. A file ingests one document; a folder ingests every supported
file in it.

```bash
# Dry run: load and chunk only, nothing stored
venv/bin/python -m app.ingestion.processor data/

# Embed and store in Qdrant. Creates the collection on first run.
venv/bin/python -m app.ingestion.processor data/ --store

# Options
#   --no-recursive   top-level files only
#   --force          re-process files even if unchanged
#   --fail-fast      stop at the first error
#   --manifest PATH  change the manifest location
```

Dry runs never write the manifest, so they cannot mark a file as stored. Re-running `--store`
skips unchanged files.

### Start the API

```bash
venv/bin/python -m uvicorn app.main:app --reload --port 8000
# http://localhost:8000/docs
```

### Start the UI

In a second terminal:

```bash
BACKEND_URL=http://localhost:8000 venv/bin/python -m streamlit run ui/app_ui.py
# http://localhost:8501
```

### Try a query

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"q":"What are the eligibility criteria for the Novo Gold card?","thread_id":"demo-1"}'
```

If `APP_API_KEY` is set, add `-H "X-API-Key: $APP_API_KEY"`.

### Run everything in Docker

```bash
docker compose up -d --build
```

| Service | URL |
|---|---|
| UI | http://localhost:8502 |
| API | http://localhost:8080 (`/docs`, `/health`) |
| Gateway | http://localhost:4010 |

Qdrant is still external, so ingestion runs on the host or in a one-off container with the same
`.env`.

---

## Configuration reference

All settings are in `app/config.py` and read from `.env`. Names are case-insensitive. The full list
with comments is in `.env.example`.

| Setting | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | `production` requires `APP_API_KEY` and `CHAT_DATABASE_URL` at startup |
| `APP_API_KEY` | unset | shared key for API callers (`X-API-Key`). Unset means no check, development only |
| `LITELLM_BASE_URL` | `http://localhost:4000/v1` | gateway address (use `:4010` with the compose file) |
| `LITELLM_API_KEY` | — | the app's virtual key (not a provider key) |
| `LITELLM_CHAT_MODEL` | `novo-chat` | model alias defined in the gateway config |
| `LLM_MAX_TOKENS` | `2000` | max output tokens per answer |
| `LLM_TIMEOUT_S` | `60` | per-request timeout |
| `CHAT_DATABASE_URL` | unset | Postgres for chat history. Unset means in-memory |
| `REDIS_URL` | unset | Redis for the semantic cache. Unset disables it |
| `SEMANTIC_CACHE_ENABLED` | `true` | turns the cache on or off |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | cosine similarity needed for a hit (tune on real questions) |
| `SEMANTIC_CACHE_TTL_S` | `86400` | cache entry lifetime |
| `GEMINI_API_KEY` | — | embeddings (required for ingestion and queries) |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | changing this means re-embedding everything |
| `EMBEDDING_DIM` | `3072` | must equal the Qdrant collection's vector size (128–3072) |
| `EMBEDDING_BATCH_SIZE` | `32` | texts per embedding request |
| `QDRANT_CLUSTER_ENDPOINT` | — | Qdrant URL (required) |
| `QDRANT_API_KEY` | — | Qdrant key (required) |
| `QDRANT_COLLECTION` | `novo_rag_db` | collection name |
| `LOGFIRE_TOKEN` | unset | sends traces to Logfire when set; otherwise console only |
| `LANGSMITH_API_KEY` | unset | enables LangChain tracing |
| `LANGSMITH_PROJECT` | `novo-rag` | LangSmith project name |
| `BACKEND_URL` | `http://localhost:8000` | where the UI sends queries |
| `UI_URL` | `http://localhost:8501` | where the API root redirects visitors |

Compose-only settings, read from `.env` by `docker-compose.yml` and not by the app:
`LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `LITELLM_DB_PASSWORD`, `CHAT_DB_PASSWORD`. The provider keys
`ANTHROPIC_API_KEY` and `GEMINI_API_KEY` are passed only to the gateway container.

**Changing things safely**

- Changing the embedding model or dimension means re-embedding everything, and the Qdrant collection
  must be recreated with the new size. The app refuses to start on a size mismatch.
- `LITELLM_SALT_KEY` must never change after first use. Changing it makes the proxy's stored
  virtual keys unreadable.
- Changing `CACHE_VERSION` (in `app/cache/semantic_cache.py`) invalidates all cached answers. Do this
  after any change to prompts or the answer pipeline.

---

## API reference

Interactive docs: `http://<host>/docs` (FastAPI, Swagger UI).

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | none | liveness message |
| GET | `/` | none | redirects to the UI |
| POST | `/query` | `X-API-Key` | run the agent for one message |
| GET | `/history/{thread_id}` | `X-API-Key` | saved messages for a thread, oldest first |
| GET | `/graph` | `X-API-Key` | Mermaid PNG of the agent graph |

**`POST /query`**

```json
{ "q": "string, 1-4000 chars", "thread_id": "string, 1-128 chars" }
```

```json
{
  "question": "…",
  "answer": "…",
  "thought_process": ["Start", "Intent: Technical", "Context Retrieved", "Synthesis: complete"],
  "status": "Answer generated.",
  "sources": ["CONTENT: …"]
}
```

Use one `thread_id` per conversation. A shared default would put every caller in one conversation.

---

## Testing

```bash
venv/bin/python -m pytest -q
```

26 tests cover:

- **Settings** (`tests/test_api_auth.py`): development and production validation, and API key checks.
- **Graph with cache** (`tests/test_graph_cache.py`): a second, similar question is answered without
  calling the LLM. The LLM, retrieval, and guardrails are faked.
- **Semantic cache** (`tests/test_semantic_cache.py`): hits, misses, wording check, namespaces. These
  need Redis Stack. They are skipped when `TEST_REDIS_URL` (default `redis://localhost:6379/0`) is not
  reachable. Start it with `docker compose up -d redis`.

The tests use only index `semcache_idx_4` and keys under `semcache:4:`. They do not clear the database.

Other checks:

```bash
PYTHONPATH=. venv/bin/python scripts/check_llm_gateway.py   # live gateway round trip
```

---

## Deployment

The repo includes Dockerfiles for the API and the UI. `docker-compose.yml` runs the full stack.

- `Dockerfile.api`: FastAPI on port 8080, single worker, non-root user, health check on `/health`.
- `Dockerfile.ui`: Streamlit on port 8501, pinned to the tested version, health check on
  `/_stcore/health`.
- Images are built from `requirements.txt`. Source is copied into the image, but `.env`, tests, data,
  and notebooks are excluded by `.dockerignore`.

**Production checklist**

1. Set `APP_ENV=production`. Startup fails without `APP_API_KEY` or `CHAT_DATABASE_URL`.
2. Pin the LiteLLM image tag (currently `v1.115.1`) and test upgrades in staging.
3. Keep the gateway, Redis, and Postgres ports on localhost or a private network. Put TLS and a
   reverse proxy in front of the API and UI.
4. Use secrets management for `.env` values instead of a file on disk.
5. Enable rate limiting at the edge. The API has no built-in limit.
6. Decide the data-retention policy for LangSmith and Logfire. Prompts and retrieved document text
   are sent there when tracing is on.

---

## Repository layout

```
PRODUCTION_RAG/
├── app/
│   ├── main.py                    FastAPI routes and auth
│   ├── config.py                  settings (pydantic-settings), production checks
│   ├── llm.py                     chat model client (gateway)
│   ├── guardrails.py              NeMo rails wrapper and grounding check
│   ├── observability.py           Logfire and LangSmith setup
│   ├── agents/
│   │   ├── graph.py               LangGraph wiring
│   │   ├── state.py               AgentState and initial_state()
│   │   ├── checkpointer.py        Postgres or in-memory chat state
│   │   └── nodes/                 input_guard, cache, planner, retriever, responder
│   ├── cache/semantic_cache.py    Redis vector cache
│   ├── services/retrieval/        Qdrant search, FlashRank reranking
│   └── ingestion/                 loaders, chunking, embedding, Qdrant store, CLI
├── guardrails/                    NeMo config, prompts, Colang rails, actions
├── deploy/litellm/config.yaml     gateway routing, fallback, keys, database
├── ui/app_ui.py                   Streamlit chat UI
├── tests/                         pytest suite
├── scripts/check_llm_gateway.py   live gateway smoke test
├── notebooks/                     experiments (not used by the app)
├── data/                          sample documents for ingestion
├── docker-compose.yml             gateway, databases, cache, API, UI
├── Dockerfile.api / Dockerfile.ui
├── requirements.txt               pinned runtime dependencies (used by Docker)
├── pyproject.toml / uv.lock       uv project metadata and lock
├── .env.example                   documented settings template
├── FIXES.md / ISSUES.md           history of fixes and open review items
└── README.md
```

---

## Known limitations

- **Office and PDF fallback need `langchain-docling`, which is not in `requirements.txt`.** The local
  venv has it, but a clean install does not. Until it is added, `.docx`, `.pptx`, `.xlsx`, and
  scanned-PDF fallback fail in Docker and in fresh installs. A dry run shows that adding
  `langchain-docling==3.0.0` brings in `docling-slim` and related packages, but not PyTorch.
- **Errors return HTTP 200.** `/query` reports internal errors in the body (`"status": "error"`), so
  clients must check the status field.
- **`sources` in `/query` returns the formatted context chunks**, not source file names. Source names
  are in the graph state (`sources`) and are not yet returned by the API.
- **`pyproject.toml` declares `deepagents`, which nothing imports.** It can be removed in the next
  dependency cleanup.
- **Single worker, no rate limiting.** Run behind a reverse proxy that enforces limits.
- **The planner's plan trace** does not show the input-guard step on allowed requests, because the
  planner replaces the plan list. The `Input guardrails: passed` entry is lost.
- `FIXES.md` and `ISSUES.md` are review logs. Some entries describe code that has since changed; the
  code is the source of truth.
- `notebooks/test_subq_model.ipynb` still shows a stale SubQ self-introduction in its saved output.
  The cell now calls the gateway, and rerunning it replaces the output.
