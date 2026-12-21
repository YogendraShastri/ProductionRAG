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

## Also changed
- `process_file` returns an `IngestionResult` (doc_id, source, page count, chunk count, chunks) instead of printing.

## Not done yet (next steps)
- Embedding stage and Qdrant store stage (providers not chosen). Plan: batch + retry/backoff, delete old vectors by `doc_id` before upsert, store the embedding model name in the payload.
- Pin embedding model name and dimension in config.
- `logfire.configure()` is not called anywhere yet, so spans are no-ops (a warning is printed).
- Tests: a small fixture file plus a chain test with a fake embedder.
- `app/ingestion/__init__.py` still holds the `main()` placeholder.
- `.doc/.ppt/.xls` legacy formats remain unsupported.
