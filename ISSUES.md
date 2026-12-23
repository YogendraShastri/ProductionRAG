# ISSUES

Full project scan: what is wrong, what is invalid syntax, where Pydantic is misused, which connections are broken, and how to fix each one.

**How this was checked**
- `py_compile` on every tracked Python file: one syntax error (`app/agents/nodes/planner.py`). All other files compile.
- Imports in `app/` compared with the dependencies in `pyproject.toml` and `requirements.txt`.
- Nothing was run end to end against the real LLM, Portkey, or Qdrant. Items marked **(verify)** need a live check.

Severity: **Blocker** = the API or agent cannot start or answer. **High** = wrong results or data risk. **Medium** = works but fragile or inconsistent. **Low** = cleanup.

---

## Status (after the fix round)

| Section | State | Notes |
|---|---|---|
| 1 Syntax | Fixed | Only `planner.py` had a syntax error; compiles now. |
| 2 Pydantic | Fixed | `AgentState` is a `TypedDict`; `initial_state()` sets every key. |
| 3 Connections | Fixed | Node renamed to `retriever`; Qdrant client is lazy and gets the unwrapped key; sources are carried to the API; embeddings moved to `app/embedding/`. |
| 4 Configuration | Fixed | `.env` path is absolute; model, URL and token limit come from settings; API checks Qdrant at startup. Provider keys are checked where used. |
| 5 API | Mostly fixed | Errors return 500; `thread_id` is generated if absent; input size limited; optional `APP_API_KEY`; `/graph` renders locally. **5.4 open:** in-memory checkpointer, needs an infrastructure choice (Postgres or Redis). |
| 6 Agent nodes | Fixed | `raise` keeps the traceback; planner errors surface as a 500; typos removed. |
| 7 Retrieval | Fixed | Single default limit from settings; unused import removed; reranker logs its fallback. |
| 8 Ingestion | Fixed | Manifest skip checks Qdrant; removed files are deleted; per-folder scope; point IDs include the folder (found and fixed during testing); PDF fallback only for mostly-scanned files. |
| 9 Dependencies | Fixed | All direct imports declared; torch removed (docling works without it); `requirements.txt` generated from the lock. |
| 10 Security | Partly | 10.1 key rotation is your action. 10.2 email in `pyproject.toml` and 10.3 `data/` gitignore are your decisions, not changed. |
| 11 Notebook | Fixed | Uses `app.llm` and the same settings. |

Deferred by decision: guardrails (`guard()` removed from the request path) and the Portkey gateway (responder now calls the LLM directly).

---

## 1. Syntax errors (Blocker)

Only one file has a syntax error. (An earlier draft also listed `state.py`; that was wrong, the file compiles.)

### 1.1 Missing comma in the planner's LLM constructor
- **File:** `app/agents/nodes/planner.py`, lines 9-10
- **Problem:** `api_key=get_settings().subq_api_key` has no comma before `base_url=...`. Python raises `SyntaxError` on import, so `app/main.py` cannot start.
- **Fix:**
  ```python
  llm = ChatOpenAI(
      model=settings.subq_model,
      api_key=settings.subq_api_key.get_secret_value(),
      base_url=settings.subq_base_url,
      max_tokens=2000,
  )
  ```
  Also see 4.1: this module calls `get_settings()` at import time and hardcodes the model and URL.

---

## 2. Pydantic misuse (High)

**Status: fixed.** `AgentState` is a `TypedDict`, the reducer is `Annotated[list, operator.add]`, `initial_state()` sets every key, the planner normalizes its answer before the routing check, and all nodes use dict access. Checked with a small graph using the real planner and responder nodes: the route resolves, and memory keeps 4 messages across two turns.

### 2.1 Graph state is a Pydantic model, but nodes use it like a dict
- **Files:** `app/agents/graph.py` line 9 (`StateGraph(AgentState)`), `app/agents/nodes/planner.py` lines 19 and 23, `app/agents/nodes/retriver.py` line 10 and 29, `app/agents/nodes/responder.py` lines 31-36 and 55.
- **Problem:** `AgentState` is a `BaseModel`, but the nodes use `state["messages"]`, `state["plan"]` and so on. A `BaseModel` is not subscriptable, so these lines raise `TypeError` at runtime. `graph.py` line 17 does the opposite: `state.current_query` uses attribute access, which conflicts with the dict access in the nodes.
- **Fix:** Pick one style. For LangGraph state, a `TypedDict` plus `Annotated[list, operator.add]` is the usual choice. If you keep Pydantic, use attribute access everywhere (`state.messages`, `state.plan`) and return dicts from nodes.

### 2.2 `Annotated[..., operator.add, Field(...)]` puts the reducer and Field in the wrong place
- **File:** `app/agents/state.py` line 7 (`messages`)
- **Problem:** LangGraph reads the reducer from `Annotated` metadata. Putting `Field(...)` in the same metadata tuple is fragile and not documented for reducers. It may work by accident in one LangGraph version and break in another.
- **Fix:** Put the reducer in one place and the description elsewhere, or use `TypedDict` (see 2.1).

### 2.3 Required fields that the entry point never provides
- **Files:** `app/agents/state.py` (`final_answer` is required), `app/main.py` lines 54-60 (`initial_state`).
- **Problem:** `final_answer` is required but `initial_state` does not set it, so state validation fails before the graph runs. The `/query` handler then returns the generic "internal error" response, which hides the real cause.
- **Fix:** Give every field that is not always set in the first step a default (`""` or `[]`), or initialize all fields in `initial_state`.

### 2.4 The planner's output is not validated against the state's schema
- **File:** `app/agents/nodes/planner.py` lines 43-54
- **Problem:** The node returns plain strings, and `current_query` is later compared with the literal `"CONVERSATIONAL"`. If the model returns `CONVERSATIONAL.` or adds a newline, routing breaks silently and the query is sent to the vector database.
- **Fix:** Normalize (`decision.strip().strip(".").upper()`) and compare against an enum or a constant. Better, ask the model for JSON (`{"route": "...", "query": "..."}`) and validate it with a small Pydantic model.

---

## 3. Broken connections between modules (Blocker / High)

### 3.1 Node name and route keys don't match, so the graph cannot compile
- **Confirmed:** `StateGraph.compile()` raises `ValueError: Found edge starting at unknown node 'retriever'`.
- **File:** `app/agents/graph.py` lines 14, 27, 31
- **Problem:**
  - The node is registered as `"retriver"` (line 14).
  - The conditional-edge map uses the key `"retriever"` (line 27).
  - `add_edge("retriever", "responder")` on line 31 refers to a node that does not exist.
  - `route_planner` returns `"retriver"`, which is not a key in the map, so the route would fail at runtime even if the graph compiled.
- **Fix:** Use one name everywhere. Rename the node, file and function to `retriever` (`app/agents/nodes/retriever.py`, `retrieve_node` stays), register `workflow.add_node("retriever", retrieve_node)`, and use the same name in the route map and in `add_edge`.

### 3.2 `guard()` is called but never defined or imported
- **File:** `app/main.py` line 67
- **Problem:** `guard(q)` raises `NameError`. Because the call sits inside the `try`, the `except` on line 89 catches it, so **every `/query` request returns the "internal error" answer**. NeMo Guardrails is also not listed in any dependency file.
- **Fix:** Either implement the guardrail gate (create `app/guardrails.py` with `guard(q) -> tuple[bool, str]`, and add `nemoguardrails` to `pyproject.toml`), or remove the call until it is ready. Do not catch and hide the error.

### 3.3 Retrieval passes Qdrant's SecretStr object as the API key
- **File:** `app/services/retrieval/qdrant_service.py` line 10
- **Problem:** `api_key=get_settings().qdrant_api_key` passes a `SecretStr`, not a string. `app/ingestion/vector_store/qdrant_store.py` correctly calls `.get_secret_value()`, so the two code paths disagree.
- **Confirmed:** importing the module raises `TypeError: Header value must be str or bytes, not <class 'pydantic.types.SecretStr'>`, so the API cannot start.
- **Fix:**
  ```python
  api_key=settings.qdrant_api_key.get_secret_value()
  ```

### 3.4 The Qdrant client is created when the module is imported
- **File:** `app/services/retrieval/qdrant_service.py` lines 8-11
- **Problem:** Importing the module opens a network client and reads settings. Any import (tests, the graph, the notebook) needs a valid `.env`, and a missing key fails with an unrelated error.
- **Fix:** Create it lazily with `@lru_cache`, the same way `_get_portkey_client` does in `responder.py`.

### 3.5 Retrieval depends on the ingestion package
- **File:** `app/services/retrieval/qdrant_service.py` line 5 (`from app.ingestion.embedding.embed_chunks import embed_query`)
- **Problem:** The query side of the app imports from the ingestion pipeline. Changing ingestion can break search. It is also the reason the retrieval code loads Google GenAI and the ingestion settings.
- **Fix:** Move the embedding code to a shared package such as `app/embedding/` and have both ingestion and retrieval import from there.

### 3.6 Search errors are turned into "no results"
- **File:** `app/services/retrieval/qdrant_service.py` lines 34-36
- **Problem:** Any exception returns `[]`. The planner then gets an empty context and the LLM answers without documents, so a Qdrant outage looks like "no answer found". Nothing signals the failure to the caller.
- **Fix:** Let the exception propagate, or return a result object with an `error` field that the responder and `/query` can show. At minimum, mark the response's `status` as a retrieval failure.

### 3.7 Retrieval loses the source file name
- **Files:** `app/services/retrieval/qdrant_service.py` lines 28-32, `app/agents/nodes/retriver.py` line 18 and 24
- **Problem:** The search returns `source`, but the node keeps only the `content` and formats each chunk as `"CONTENT: ..."`. The `sources` field in `/query` therefore has no file names, so answers cannot be cited.
- **Fix:** Carry `{content, source, score}` through the state and return it to the API. Keep the plain text only for the prompt.

### 3.8 Two different LLM gateways and hardcoded model names
- **Files:** `app/agents/nodes/planner.py` lines 8-10 (ChatOpenAI, hardcoded URL and model), `app/agents/nodes/responder.py` lines 14-21 and 81-84 (Portkey, settings-based)
- **Problem:** The planner ignores `Settings.subq_model` and `Settings.subq_base_url`, and it does not go through Portkey, so it has no caching, logging of gateway calls, or key rotation in one place. Changing the model means editing code.
- **Fix:** Use the same client path for both nodes and read the model and URL from `Settings`.

### 3.9 Embedding client is recreated on every query
- **File:** `app/ingestion/embedding/embed_chunks.py`, `embed_query` calls `_client(settings)` each time
- **Problem:** Each user request builds a new `genai.Client`, which adds latency and connection setup on every search.
- **Fix:** Cache the client with `@lru_cache` (the same pattern as `responder.py`).

### 3.10 `main.py` configures logfire itself, bypassing `setup_observability`
- **File:** `app/main.py` lines 9-10
- **Problem:** The API calls `logfire.configure(token=...)` directly. The CLI calls `setup_observability()`. Two configuration paths can diverge (for example, one sets `send_to_logfire` and the other does not).
- **Fix:** Call `setup_observability("rag-api")` from `main.py`, and drop the direct `logfire.configure` call.

---

## 4. Configuration and settings (High / Medium)

### 4.1 Hardcoded model and URL in the planner
- **File:** `app/agents/nodes/planner.py` lines 8-10
- **Problem:** Duplicates `Settings.subq_model` and `Settings.subq_base_url`. Also calls `get_settings()` at import time (see 3.4).
- **Fix:** See 1.1.

### 4.2 `.env` is found relative to the current directory
- **File:** `app/config.py`, `SettingsConfigDict(env_file=".env")`
- **Problem:** Running from another folder (for example `cd app && python ...`, or an IDE that starts elsewhere) silently ignores `.env`. The app then fails with "field required" errors that do not mention the path.
- **Fix:** Use an absolute path: `env_file=Path(__file__).resolve().parents[1] / ".env"`.

### 4.3 Observability needs Qdrant keys
- **Files:** `app/observability.py` (`get_settings()`), `app/config.py` (`qdrant_url` and `qdrant_api_key` are required)
- **Problem:** `setup_observability()` loads the full `Settings`, so a dry-run ingest (`python -m app.ingestion.processor data` without `--store`) fails if the Qdrant keys are missing, even though it never talks to Qdrant.
- **Fix:** Read only `LOGFIRE_TOKEN` in `setup_observability` (for example with a small `LogfireSettings` class), or make the Qdrant fields optional and check them where they are used.

### 4.4 Required fields are declared as required for every entry point
- **File:** `app/config.py`
- **Problem:** Only the API needs the LLM and Qdrant keys, but they are all required by the one `Settings` class. The notebook and ingestion must work around it (they were made optional in an earlier fix, but the retrieval and responder modules still raise late).
- **Fix:** Split into `IngestionSettings`, `RetrievalSettings` and `ApiSettings`, or keep one class and validate the required keys at each entry point with clear messages.

### 4.5 Embedding dimension is not checked against the collection at startup
- **Files:** `app/config.py` (`embedding_dim`), `app/services/retrieval/qdrant_service.py` (query path)
- **Problem:** The ingestion path checks the collection's vector size (`ensure_collection`), but the query path does not. If `EMBEDDING_DIM` changes, search fails at query time with a Qdrant error instead of a clear message at startup.
- **Fix:** Call the same check in a FastAPI `lifespan` handler, or in `qdrant_service` on first use.

---

## 5. API (`app/main.py`) (High / Medium)

### 5.1 Errors return HTTP 200
- **File:** `app/main.py` lines 89-97
- **Problem:** The error branch returns a normal JSON body with status 200. Clients and monitoring cannot tell a failure from a success.
- **Fix:** `raise HTTPException(status_code=500, detail=...)`, or return `JSONResponse(status_code=500, ...)`.

### 5.2 Every user shares one memory thread by default
- **File:** `app/main.py` line 26 (`thread_id: Optional[str] = "default_user"`)
- **Problem:** Clients that do not send a thread ID all write to the same conversation, so one user's history leaks into another's answers.
- **Fix:** Make `thread_id` required, or generate a UUID per session on the server.

### 5.3 No authentication, rate limiting, or input size limit
- **File:** `app/main.py`, `QueryRequest.q: str` (no `max_length`)
- **Problem:** Anyone who can reach the server can call `/query` and spend LLM and Qdrant quota. Very long input also goes straight to the planner.
- **Fix:** Add an API key or auth dependency, `Field(max_length=...)` on `q` and `thread_id`, and a rate limit at the gateway or in middleware.

### 5.4 In-memory checkpointer
- **File:** `app/agents/graph.py` lines 35-37 (`MemorySaver()`)
- **Problem:** Conversation memory lives in process memory. It is lost on restart, does not work across several Cloud Run instances, and grows without limit.
- **Fix:** Use a persistent checkpointer (for example Postgres or Redis; `redis` is already in `requirements.txt`), and set a retention policy.

### 5.5 `/graph` depends on an external service
- **File:** `app/main.py` lines 34-43
- **Problem:** `draw_mermaid_png()` calls a public rendering service, so the endpoint fails when that service is down or blocked, and it returns an error dict with status 200.
- **Fix:** Return the Mermaid source text (`get_graph().draw_mermaid()`), or render locally. Also return 5xx on failure.

### 5.6 Logfire messages use f-strings
- **File:** `app/main.py` line 69; also `app/services/retrieval/ranking_service.py` line 36 and others
- **Problem:** Logfire supports structured fields. f-strings turn the values into one string, so you cannot filter or aggregate on them in the dashboard.
- **Fix:** `logfire.info("Request blocked by guardrails", thread_id=thread_id)`.

---

## 6. Agent nodes (Medium / Low)

### 6.1 Responder re-raises with `raise e`
- **File:** `app/agents/nodes/responder.py` lines 101-103
- **Problem:** `raise e` resets the traceback to this line. Use `raise` to keep the original stack.
- **Fix:** Replace `raise e` with `raise`.

### 6.2 Hardcoded `max_tokens` and model
- **File:** `app/agents/nodes/responder.py` line 83 (`max_tokens=2000`), and `planner.py` line 11
- **Problem:** Duplicates a setting that should live in `Settings`.
- **Fix:** Add `llm_max_tokens` to `Settings` and read it in both nodes.

### 6.3 Portkey constructor argument (verify)
- **File:** `app/agents/nodes/responder.py` line 19 (`Authorization=f"Bearer ..."`)
- **Problem:** Passing `Authorization` as a constructor keyword looks unusual for the Portkey SDK. The standard way is to pass the provider key through `virtual_key` or the `Authorization` header via `default_headers`. (verify) Check the installed `portkey-ai` version's `Portkey.__init__` signature.
- **Fix:** Confirm the signature with `inspect.signature(Portkey.__init__)` and use the documented way to set the provider key.

### 6.4 Planner has no fallback when the LLM call fails
- **File:** `app/agents/nodes/planner.py` line 41
- **Problem:** `llm.invoke` is not in a try block, so a provider outage fails the whole request.
- **Fix:** Catch the error, log it, and route to a safe default (for example a friendly "service unavailable" answer).

### 6.5 Stray f-string with no placeholders
- **File:** `app/agents/nodes/retriver.py` line 28 (`f"Found technical context."`)
- **Fix:** Remove the `f`.

### 6.6 Misspelled name
- **Files:** `app/agents/nodes/retriver.py` (file, function is `retrieve_node`), `app/agents/graph.py` line 14
- **Problem:** "retriver" should be "retriever". This is the source of issue 3.1.
- **Fix:** Rename the file and the node.

---

## 7. Retrieval service details (Low / Medium)

### 7.1 Two different default `limit` values
- **File:** `app/services/retrieval/qdrant_service.py` line 13 (`limit: int = 8`) and `retriver.py` line 15 (`limit=15`)
- **Problem:** The caller always passes 15, so the default is misleading.
- **Fix:** Remove the default or make it match the caller.

### 7.2 Unused import
- **File:** `app/services/retrieval/qdrant_service.py` line 3 (`from qdrant_client.http import models`)
- **Fix:** Remove it.

### 7.3 Reranker log message is malformed
- **File:** `app/services/retrieval/ranking_service.py` line 36 (`"Reranker] Sending ..."`)
- **Fix:** `"[Reranker] Sending ..."`.

### 7.4 Silent fallback on ranker construction
- **File:** `app/services/retrieval/ranking_service.py` lines 15-19
- **Problem:** A bare `except Exception` that falls back to `Ranker()` hides the cause (for example a bad cache directory). The `/tmp/flashrank` path is also hardcoded.
- **Fix:** Log the exception with `logfire.exception`, and read the cache directory from `Settings`.

### 7.5 Reranker fallback returns documents in the original order
- **File:** `app/services/retrieval/ranking_service.py` line 64 (`return documents[:top_n]`)
- **Problem:** The fallback is correct, but it is not logged as a fallback, so a broken reranker looks like normal output.
- **Fix:** Log a warning and set a flag in the response's `status`.

---

## 8. Ingestion pipeline (Medium)

### 8.1 Manifest can say "unchanged" when Qdrant has lost the data
- **File:** `app/ingestion/processor.py`, `Manifest` and `process_directory`
- **Problem:** A file is skipped if its mtime and size match the manifest. If the collection was recreated or the points were deleted, the manifest still says the file is stored, and the next `--store` run skips it.
- **Fix:** Before skipping, check that the `doc_id` exists in Qdrant (one cheap `count` with a filter), or document that `--force` is required after any collection reset.

### 8.2 Default manifest path is relative to the current directory
- **File:** `app/ingestion/processor.py`, CLI `--manifest` default `.ingest_manifest.json`
- **Problem:** Running from another folder creates a second manifest and re-stores everything.
- **Fix:** Default to a path next to the project root, or derive it from the collection name.

### 8.3 Same relative path from two folders overwrites the other folder's vectors
- **Files:** `app/ingestion/processor.py` (`source` is the path relative to the root), `app/ingestion/vector_store/qdrant_store.py` (`upsert_document` deletes by `source`)
- **Problem:** Ingesting `data/` and then `other/data/` into the same collection: both use `source="Novo_Products.pdf"`, and the second run deletes the first run's points because they have the same `source` and a different `doc_id`.
- **Fix:** Add a namespace to the source key, for example the root folder name or a `collection_scope` field, and include it in the delete filter.

### 8.4 Removed files are never deleted from Qdrant
- **File:** `app/ingestion/processor.py` (`process_directory`)
- **Problem:** Known and documented in `FIXES.md`. Deleting a file from `data/` leaves its vectors in the collection, so answers can still come from documents that no longer exist.
- **Fix:** After a folder run, compare the manifest's sources with the files on disk and delete the points for missing sources.

### 8.5 Whole-file Docling fallback for a single empty page
- **File:** `app/ingestion/loaders/pdf_loader.py`, `parse_pdf`
- **Problem:** If one page has no text, the whole PDF is re-parsed with Docling (slow, uses a lot of memory). Scanned pages are the only case that needs it.
- **Fix:** Re-parse only the empty pages, or only fall back when most pages are empty.

### 8.6 HTML loader needs `lxml`, which is not declared
- **File:** `app/ingestion/loaders/html_loader.py` (`bs_kwargs={"features": "lxml"}`)
- **Problem:** `lxml` is present in `uv.lock` only as a transitive dependency. If that dependency is removed, HTML ingestion fails at runtime.
- **Fix:** Add `lxml` to `pyproject.toml` and `requirements.txt`.

### 8.7 Leftover placeholder in the package
- **File:** `app/ingestion/__init__.py` (`def main(): print("Hello from production-rag!")`)
- **Fix:** Delete it, or make it the CLI entry point.

### 8.8 Leftover default file name in a loader's `__main__`
- **File:** `app/ingestion/loaders/pdf_loader.py` (`"Mahindra_Thar_Car_Manual.pdf"` default)
- **Fix:** Remove the default or point it at a file in `data/`.

### 8.9 Chunk metadata is duplicated into every payload
- **File:** `app/ingestion/vector_store/qdrant_store.py` (`payload={**chunk.metadata, "text": ..., ...}`)
- **Problem:** The payload stores the full metadata dict for each chunk. For large PDFs with per-page metadata this adds storage and makes the `text` field appear twice in some loaders' output.
- **Fix:** Keep only the fields you query or display, and check the loaders for duplicate keys.

---

## 9. Dependencies and packaging (High)

The app imports several packages that are not declared in `pyproject.toml`, and the two dependency files disagree on versions. Deployments built from `requirements.txt` (Cloud Run) and local `uv` installs will behave differently.

### 9.1 Imported but not declared in `pyproject.toml`
Declared in `requirements.txt` only, or not at all: `fastapi`, `uvicorn`, `langgraph`, `langchain-openai`, `portkey-ai`, `flashrank`, `langchain-core`, `langchain-text-splitters`, `pydantic`, `nemoguardrails` (planned), `lxml`.
- **Fix:** Add every direct import to `pyproject.toml`, then regenerate `uv.lock` with `uv lock`.

### 9.2 Declared in `pyproject.toml` but missing from `requirements.txt`
`google-genai` (used by the embedder) and `langchain-docling` (used by the PDF, HTML-fallback and Office loaders). A Cloud Run image built from `requirements.txt` will fail on the first ingestion or embedding import.
- **Fix:** Add both to `requirements.txt` with pinned versions, or generate `requirements.txt` from `uv export`.

### 9.3 Version conflicts between the two files
| Package | `pyproject.toml` | `requirements.txt` |
|---|---|---|
| `langchain` | `>=1.7.0` | `==1.2.18` |
| `langchain-community` | `>=0.4.2` | `==0.4.1` |
| `logfire` | `>=6.3.0` | `[fastapi,requests]==4.32.1` |
| `qdrant-client` | `>=1.21.0` | `==1.17.1` |
| `pydantic-settings` | `>=2.16.4` | `==2.16.4` (matches) |

- **Problem:** The pins in `requirements.txt` are older than the minimums in `pyproject.toml`. `logfire` 4.32.1 does not satisfy `>=6.3.0`, so the two files describe different environments.
- **Fix:** Use one source of truth. Keep `pyproject.toml` for development and generate `requirements.txt` from `uv export --no-hashes`, so the pins match `uv.lock`.

### 9.4 `torch` is a direct dependency
- **File:** `pyproject.toml` (`"torch>=2.16.0"`)
- **Problem:** `requirements.txt` says PyTorch is excluded because it causes Cloud Run build timeouts. `pyproject.toml` adds it unconditionally. The code uses FlashRank (ONNX), not torch directly, so the direct declaration is probably not needed. (verify) Check whether `langchain-docling` pulls it in before removing it.
- **Fix:** Remove `torch` from `pyproject.toml` if it is only transitive, or put it in an optional extra for local ingestion.

### 9.5 Empty README
- **File:** `README.md` (0 bytes)
- **Fix:** Add setup, run commands (`python -m app.ingestion.processor`, `uvicorn app.main:app`), and the env variables from `.env.example`.

---

## 10. Security and secrets (High)

### 10.1 `.env` contains live keys
- **File:** `.env` (gitignored, correct)
- **Problem:** Not committed, which is correct. But the file holds working keys for Gemini, SubQ, Qdrant, Logfire and LangSmith. Anyone with access to the laptop or a copied backup has them.
- **Fix:** Rotate any key that has been pasted into a chat, screenshot, or shared doc. Use Google Secret Manager for Cloud Run instead of a `.env` file.

### 10.2 Personal email in `pyproject.toml`
- **File:** `pyproject.toml` (`authors`)
- **Fix:** Remove the email if the repo will be shared.

### 10.3 `data/` holds client documents and is not ignored
- **Problem:** `data/` contains `Novo_*` business files and is currently untracked, not gitignored. A `git add .` would commit it.
- **Fix:** Decide whether it belongs in the repo. If not, add `data/` to `.gitignore`.

### 10.4 Errors and prompts may be logged in full
- **Files:** `app/agents/nodes/responder.py` (`logfire.error(f"LLM Generation failed: {e}")`), `app/main.py` line 90
- **Problem:** Exception text from the LLM provider can include request fragments. Logfire will store them.
- **Fix:** Log the error type and a request ID, not the full message, and scrub sensitive fields.

---

## 11. Notebook (Low)

### 11.1 `notebooks/test_subq_model.ipynb` builds its own LLM client
- **Problem:** The notebook hardcodes the model and URL and reads the key with `os.getenv`, so it can drift from `app/config.py`. It also imports `SystemMessage` and `HumanMessage` without using them consistently.
- **Fix:** Use `from app.config import get_settings` and the same settings as the app.

---

## 12. Suggested order of work

1. **Blockers:** fix 1.1, 2.1, 2.3, 3.1 and 3.2. Until these are done, the API cannot answer a question.
2. **Retrieval correctness:** 3.3, 3.6, 3.7, 4.5.
3. **Dependencies:** 9.1-9.3. Do this before the next Cloud Run deploy.
4. **Ingestion data safety:** 8.1, 8.3, 8.4.
5. **API hardening:** 5.1-5.3, 10.1.
6. **Cleanup:** everything else.

After the blockers are fixed, run:
```bash
venv/bin/python -m compileall -q app
venv/bin/python -m app.ingestion.processor data           # dry run, no writes
venv/bin/uvicorn app.main:app --reload                    # then POST /query
```
