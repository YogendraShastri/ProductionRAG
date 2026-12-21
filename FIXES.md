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

## Also changed
- `process_file` returns an `IngestionResult` (doc_id, source, page count, chunk count, chunks) instead of printing.

## Not done yet (next steps)
- Deletion sync: files removed from the folder (or edited) still leave old vectors in Qdrant. Needs the store stage: delete by previous `doc_id` / by `source`. The manifest currently means "chunked", not "stored"; update it only after a successful upsert once the store exists.
- Concurrency (process pool for parsing, batched embedding across files). Start sequential, measure first.
- Qdrant store stage (embedding is done, see section 8). Plan: batch + retry/backoff, delete old vectors by `doc_id` before upsert, store the embedding model name in the payload.
- `logfire.configure()` is not called anywhere yet, so spans are no-ops (a warning is printed).
- Tests: a small fixture file plus a chain test with a fake embedder.
- `app/ingestion/__init__.py` still holds the `main()` placeholder.
- `.doc/.ppt/.xls` legacy formats remain unsupported.
