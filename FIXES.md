# FIXES

Review of the initial ingestion scaffold (loaders + chunker + processor), and what was changed.

## 1. `processor.py` was a non-working stub
- **Problem:** `from loaders import ...` breaks when run from the project root; `Settings` was imported but unused; `process_file` had no body.
- **Fix:** absolute imports (`app.ingestion.loaders.*`), unused import removed, `process_file` implemented as the chain `load -> chunk`. Run it with `uv run python -m app.ingestion.processor <file>`.

## 2. Loader / chunker contract mismatch
- **Problem:** loaders return `list[Document]`, but `chunk_text` took a plain `str`. Joining pages into a string would lose page numbers and source metadata (needed for citations, filters, deletes).
- **Fix:** `chunk_text` replaced by `chunk_documents(docs, doc_id)` in `app/ingestion/chunking/chunking_document.py`. It uses `split_documents`, so each chunk keeps its page's metadata. Empty pages are dropped.

## 3. No defined chunk shape / not idempotent
- **Problem:** no stable identity for chunks, so re-ingesting a file would duplicate vectors.
- **Fix:** every chunk now carries `source`, `doc_id`, `chunk_index`, `chunk_id` (plus `page` from the loader where available).
  - `doc_id` = SHA-256 of the file contents (same content under a new name = same document).
  - `chunk_id` = `uuid5(doc_id:chunk_index)`: deterministic and a valid Qdrant point ID, so re-ingest = upsert.

## 4. No file-type dispatcher
- **Problem:** nothing mapped a file to the right loader.
- **Fix:** `LOADERS` extension map in `processor.py` (`.pdf .html .htm .txt .md .csv .docx .pptx .xlsx`). Unknown types raise a clear `ValueError` listing supported types; missing files raise `FileNotFoundError`. New formats = one line in the map.

## 5. Config too strict for ingestion
- **Problem:** `gemini_api_key` and `subq_api_key` were required, so ingestion could not start without the subq key.
- **Fix:** both are now optional (`SecretStr | None = None`) in `app/config.py`. Qdrant settings stay required. Each entrypoint should check for the keys it needs.

## 6. Folder ingestion (file path -> one file, folder path -> every file)
- **Problem:** only single files could be ingested.
- **Fix:** a batch layer on top of `process_file` in `processor.py`:
  - `process_path(path)` is the single entrypoint: a file path processes just that file, a folder path processes every supported file inside it. It always returns a `BatchResult`.
  - `discover_files` walks the folder (recursive by default, `--no-recursive` for top level only). It ignores hidden files/folders (`.git`, `.DS_Store`) and Office temp files (`~$x.docx`), and reports unsupported files as `skipped_unsupported` instead of dropping them silently.
  - **Failure isolation:** each file runs in its own try/except. A bad file goes into `failed` with its error and the batch continues. `--fail-fast` re-raises the first error instead.
  - **Skip unchanged:** with `--manifest file.json`, a `Manifest` records `source -> {doc_id, mtime, size}` after each success. On re-run, files with the same mtime and size are skipped without re-hashing. The manifest is saved in a `finally`, so progress survives a crash or Ctrl-C. Failed files are not recorded, so they are retried next run.
  - **Hook for the next stages:** `process_directory(..., on_result=callback)` calls the callback per file as soon as it is chunked (embed -> store goes there) and then drops the chunks from memory, so a large folder is not held in RAM.
  - `BatchResult.summary()` gives counts (succeeded / failed / skipped / total chunks); each file gets a logfire child span under one `ingest directory` span, with progress logged.
- **CLI:** `uv run python -m app.ingestion.processor <file-or-folder> [--no-recursive] [--fail-fast] [--manifest m.json]`.

## 7. `source` collided for same-named files
- **Problem:** `source` was only the file name, so `a/README.md` and `b/README.md` looked identical in metadata.
- **Fix:** `process_file(path, root=...)` stores `source` as the path relative to the folder root (`hr/leave.pdf`). For a single file it is still just the file name.

## Verified
Manually run on a temp folder with nested duplicates, a hidden folder, an unsupported `.png` and a corrupt PDF: 3 ingested, corrupt PDF reported as failed, hidden and `.png` skipped; re-run with the manifest skipped the 3 unchanged files and retried only the failed one; single-file path processed one file; `--fail-fast` raised on the corrupt PDF. No automated tests yet.

## 8. Embedding stage (`gemini-embedding-2`)
- **Added:** `app/ingestion/embedding/embed_chunks.py` with `embed_chunks(chunks)` (one vector per chunk, in order) and `embed_query(text)` for the retrieval side later.
- **Config pinned** in `app/config.py`: `embedding_model="gemini-embedding-2"`, `embedding_dim=3072` (allowed 128-3072; matches the existing Qdrant collection), `embedding_batch_size=32`. The Qdrant collection size must match `embedding_dim`; changing model or dimension means re-embedding everything.
- **Model-specific behaviour handled** (from the Gemini docs):
  - No `task_type` for this model. The task is a text prefix: documents are `title: {title} | text: {content}` (`none` if no title), queries are `task: search result | query: {content}`. Index and query must use matching prefixes.
  - A plain list of strings is aggregated into ONE vector, so each text is wrapped in its own `Content` to get one vector per chunk.
  - Non-default dimensions are renormalized by the API, so no manual L2 step.
- **Robustness:** batching; retries with exponential backoff on 429/5xx (5 attempts); checks that the vector count and dimension match, and raises if not. A missing `GEMINI_API_KEY` raises a clear error.
- **Dependency:** `google-genai` added with `uv add` (pyproject.toml + uv.lock).
- **Verified live:** 2 texts gave 2 vectors of 1536 dims (the dimension tested at the time; default is now 3072) with norm 1.0; a query about the Thar engine scored 0.87 against the matching text and 0.51 against an unrelated one.
- **Not wired into `process_file` / `process_directory` on purpose:** embedding costs API calls, so it should be attached through `on_result` together with the Qdrant store stage, not on its own.
- **Caveats:** the docs don't state a max batch size or rate limits, so 32 is a conservative default to tune. Input over 8,192 tokens is silently truncated; current chunks (~1500 chars) are far below that.

### Qdrant check (read-only)
`enterprise_rag` already exists on the cluster: unnamed vector, size **3072**, **Cosine**, 0 points, no payload indexes. This matches `embedding_dim=3072`. `qdrant-client` added to pyproject.toml / uv.lock. Still to do in the store stage: payload indexes on `doc_id` and `source`.

## 9. Qdrant store stage + `--store` run
- **Added:** `app/ingestion/vector_store/qdrant_store.py`:
  - `ensure_collection`: creates the collection if missing (cosine, `embedding_dim`), refuses to run if an existing collection has a different vector size, and creates keyword payload indexes on `doc_id` and `source` (safe to repeat).
  - `upsert_document`: upserts points in batches of 64 (ID = `chunk_id`; payload = chunk metadata + `text` + `embedding_model`), **then** deletes points with the same `source` but a different `doc_id`. Upsert-before-delete means a crash never leaves a document with no vectors, and edited files do not leave old chunks behind.
- **Wiring:** `make_store_callback()` in `processor.py` (ensure collection once, then per file: embed -> upsert) is passed as `on_result`. `process_path` now calls `on_result` for a single file too.
- **CLI:** `--store` writes to Qdrant; without it the run is a dry run (load + chunk only, nothing embedded or written). `--force` re-processes unchanged files. The manifest (default `.ingest_manifest.json`, gitignored) is only used with `--store`, so a dry run cannot mark files as stored.
- **Bug found on first real run, fixed:** the vector-size check assumed `config.params.vectors` is a `VectorParams`; the installed client returns `{"": VectorParams}` for an unnamed vector, so the check read the size as `None` and refused a correct 3072 collection. It now handles both shapes. The in-memory test missed it because local mode returns the other shape.
- **Verified:**
  - Dry run on `data/` (txt, pdf, xlsx, pptx): 4 files, 0 failed, 39 chunks.
  - Store logic on an in-memory Qdrant with fake vectors: 39 points; re-run gave 39 (no duplicates); after editing a file each source had exactly one `doc_id` (old version removed); the vector-size guard raised on a mismatch.
  - **Not yet run against the real cluster or with real embeddings** on this data.

## 10. `logfire.configure()` was never called
- **Problem:** spans and logs were silently dropped (only a `LogfireNotConfiguredWarning`).
- **Fix:** `app/observability.py` with `setup_observability(service_name)`: configures logfire once per process, passing the token from `Settings` (pydantic-settings reads `.env` but does not export it to `os.environ`, so logfire would not find `LOGFIRE_TOKEN` on its own). `send_to_logfire="if-token-present"`: with no token it still logs to the console and sends nothing. Called from the ingestion CLI (`service_name="rag-ingestion"`) and, as a safe no-op if already configured, from the public entrypoints `process_file` / `process_directory`, so importing them from a notebook or script no longer triggers `LogfireNotConfiguredWarning` (first call wins, so the CLI's service name is kept). Loaders, chunker and embedder still never configure logfire; the future API entrypoint should call `setup_observability()` itself.

## 11. Traces: skipped files invisible, embed/upsert outside the file span
- **Symptom:** Logfire showed a single 2 ms `ingest directory` span with no per-step spans.
- **Cause 1:** that run skipped all 4 files as unchanged (manifest), and skips logged nothing. Now each skip logs `skipped unchanged file` with its source, so a run is never an empty trace. Use `--force` to re-process.
- **Cause 2:** `on_result` (embed + Qdrant upsert) was called by `process_directory` after `process_file` had closed its span, so those spans were siblings, not children. `process_file` now takes `on_result` and calls it inside its own span. A trace per file is now: `ingest file` > loader span (e.g. `PDF Parsing`) > `document chunking` > `embed chunks` > `qdrant upsert`, all under one `ingest directory` span.

## Also changed
- `process_file` returns an `IngestionResult` (doc_id, source, page count, chunk count, chunks) instead of printing.

## 12. App crashed on startup: `SecretStr` passed to Qdrant client
- **Symptom:** `uvicorn app.main:app` failed on import with `TypeError: Header value must be str or bytes, not <class 'pydantic.types.SecretStr'>`.
- **Cause:** `app/services/retrieval/qdrant_service.py` passed `qdrant_api_key` (a `SecretStr`, so the value is masked) straight to `QdrantClient`. The client forwards it as an HTTP header, and httpx only accepts strings.
- **Fix:** `api_key=get_settings().qdrant_api_key.get_secret_value()`. This matches `app/ingestion/vector_store/qdrant_store.py`, which already unwraps the key.

## 13. App crashed on startup: `logfire.configure` got a function, not settings
- **Symptom:** `AttributeError: 'functools._lru_cache_wrapper' object has no attribute 'logfire_token'`.
- **Cause:** `app/main.py` wrote `get_settings.logfire_token`. `get_settings` is the cached function, so the attribute was looked up on the wrapper, not on a `Settings` object. It also skipped the `SecretStr` unwrapping and duplicated the logfire setup that `app/observability.py` already does.
- **Fix:** `main.py` now calls `setup_observability()`, which calls `get_settings()` and unwraps the token. The unused `logfire`, `get_settings` and `os` imports were removed.

## 14. `/query` failed: `UnboundLocalError` on `initial_state`
- **Symptom:** `UnboundLocalError: cannot access local variable 'initial_state'`.
- **Cause:** `main.py` imports the function `initial_state` from `app/agents/state.py`, then writes `initial_state = initial_state(q)` inside `query()`. Assigning to the name makes it local to the whole function, so the right-hand side reads the still-unbound local.
- **Fix:** the local variable is renamed to `state`, and `rag_agent.invoke(state, ...)` uses it.

## 15. `/query` failed: `'AgentState' object is not subscriptable`
- **Cause:** the state was changed to a pydantic `AgentState` (commit `d4734a1`), and the nodes were updated to attribute access (`state.messages`). The router in `app/agents/graph.py` (`route_planner`) still used dict indexing (`state["current_query"]`), so every request failed after the planner step.
- **Fix:** `state.current_query`. Verified: a conversational question and a technical question (Qdrant search, FlashRank rerank, 5 sources) both return 200.
- **Note:** the technical test answered "no information about Kubernetes". The top rerank score was about 1.5e-5, so the knowledge base probably lacks that content. This is a data question, not a code bug.

## 16. Backup chat model (Gemini) when SubQ fails
- **Added:** `get_chat_model()` in `app/llm.py` now returns the SubQ `ChatOpenAI` with a `ChatGoogleGenerativeAI` backup attached via `with_fallbacks`. Any exception from the primary call (network error, timeout, rate limit, 5xx) retries the same prompt on Gemini. The planner and responder both use it, so neither changed.
- **Config:** new `gemini_chat_model` setting in `app/config.py` (default `gemini-2.5-flash`). If `GEMINI_API_KEY` is not set, there is no backup and SubQ errors propagate as before.
- **Dependency:** `langchain-google-genai==2.1.12` added to `pyproject.toml` and `requirements.txt`. Installing it upgraded `google-genai` from 1.75.0 to 3.12.0, which breaks the pinned `google-cloud-aiplatform` (`<2.0.0`). `google-genai` was pinned back to 1.75.0 in the venv.
- **Verified:** SubQ was pointed at a dead port; the request still returned `pong` from Gemini.
- **Not done:** the fallback is not logged, so a switch to Gemini is invisible in Logfire.

## Open items from these runs
- `pyproject.toml` still says `google-genai>=3.12.0`, which conflicts with `google-cloud-aiplatform`. Pinning it to `<2` (or updating aiplatform) is a decision for later.
- `pip check` reports protobuf, opentelemetry and pandas conflicts. These predate this work.
- LangSmith prints 401 errors on every request because tracing is on without a valid `LANGSMITH_API_KEY`. Set the key or turn tracing off in `.env`.
- Qdrant client 1.17.1 warns it is incompatible with server 1.20.4 (minor version gap is more than 1). Upgrading the client would silence it.
- `/query` returns `documents` (formatted prompt strings) as `sources`. The structured `state.sources` is never returned.

## Not done yet (next steps)
- Deletion sync: edited files are cleaned up (section 9), but files *removed* from the folder still leave vectors in Qdrant. The manifest is now written only after a successful `--store` upsert; deleted source files are still not detected.
- Concurrency (process pool for parsing, batched embedding across files). Start sequential, measure first.
- Tests: a small fixture file plus a chain test with a fake embedder.
- `app/ingestion/__init__.py` still holds the `main()` placeholder.
- `.doc/.ppt/.xls` legacy formats remain unsupported.
