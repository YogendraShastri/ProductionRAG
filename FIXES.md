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

## Not done yet (next steps)
- Deletion sync: edited files are cleaned up (section 9), but files *removed* from the folder still leave vectors in Qdrant. The manifest is now written only after a successful `--store` upsert; deleted source files are still not detected.
- Concurrency (process pool for parsing, batched embedding across files). Start sequential, measure first.
- Tests: a small fixture file plus a chain test with a fake embedder.
- `app/ingestion/__init__.py` still holds the `main()` placeholder.
- `.doc/.ppt/.xls` legacy formats remain unsupported.
