import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import logfire
from langchain_core.documents import Document
from app.config import Settings, get_settings
from app.observability import setup_observability
from app.ingestion.chunking.chunking_document import chunk_documents
from app.ingestion.embedding.embed_chunks import embed_chunks
from app.ingestion.loaders.html_loader import parse_html
from app.ingestion.loaders.office_loader import parse_office
from app.ingestion.loaders.pdf_loader import parse_pdf
from app.ingestion.loaders.text_loader import parse_text
from app.ingestion.vector_store.qdrant_store import ensure_collection, get_client, upsert_document

# File extension -> loader. Add new formats here.
LOADERS: dict[str, Callable[[str], list[Document]]] = {
    ".pdf": parse_pdf,
    ".html": parse_html,
    ".htm": parse_html,
    ".txt": parse_text,
    ".md": parse_text,
    ".csv": parse_text,
    ".docx": parse_office,
    ".pptx": parse_office,
    ".xlsx": parse_office,
}


@dataclass
class IngestionResult:
    doc_id: str
    source: str
    num_pages: int
    num_chunks: int
    chunks: list[Document] = field(repr=False, default_factory=list)


def file_hash(path: Path) -> str:
    """SHA-256 of the file contents; identifies a document independent of its name."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_file(file_path: str) -> list[Document]:
    """Pick a loader by file extension and return its Documents."""
    suffix = Path(file_path).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {sorted(LOADERS)}")
    return loader(file_path)


def process_file(
    file_path: str,
    root: Path | None = None,
    on_result: Callable[["IngestionResult"], None] | None = None,
) -> IngestionResult:
    """
    Run the ingestion chain for one file: load -> chunk -> `on_result`
    (the embed -> store step). `on_result` runs inside this file's span, so one
    trace shows every stage of a file: load, chunk, embed, upsert. When given,
    chunks are dropped from the returned result afterwards to free memory.

    `source` is the path relative to `root` (e.g. "hr/leave.pdf") so files with
    the same name in different folders don't collide. Without `root` it is just
    the file name.
    """
    setup_observability()  # no-op if already configured
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(file_path)
    source = path.relative_to(root).as_posix() if root else path.name

    with logfire.span("ingest file", source=source):
        doc_id = file_hash(path)
        docs = load_file(str(path))

        for d in docs:
            d.metadata["source"] = source
            d.metadata["doc_id"] = doc_id

        chunks = chunk_documents(docs, doc_id=doc_id)
        logfire.info("ingestion complete", doc_id=doc_id, pages=len(docs), chunks=len(chunks))
        result = IngestionResult(
            doc_id=doc_id,
            source=source,
            num_pages=len(docs),
            num_chunks=len(chunks),
            chunks=chunks,
        )
        if on_result:
            on_result(result)
            result.chunks = []
        return result



def make_store_callback(
    settings: Settings | None = None, client=None
) -> Callable[["IngestionResult"], None]:
    """
    Build the embed -> store step. Plug it into `on_result`.
    Sets up the Qdrant collection once, then for each file: embed its chunks and
    upsert them (replacing any older version of the same source).
    """
    settings = settings or get_settings()
    client = client or get_client(settings)
    ensure_collection(client, settings)

    def store(result: "IngestionResult") -> None:
        vectors = embed_chunks(result.chunks, settings) if result.chunks else []
        upsert_document(client, settings, result.source, result.doc_id, result.chunks, vectors)

    return store


# --------------------------------------------------------------------------
# Folder / batch ingestion
# --------------------------------------------------------------------------


@dataclass
class BatchResult:
    succeeded: list[IngestionResult] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (source, error)
    skipped_unsupported: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)

    @property
    def total_chunks(self) -> int:
        return sum(r.num_chunks for r in self.succeeded)

    def summary(self) -> str:
        return (
            f"succeeded={len(self.succeeded)} failed={len(self.failed)} "
            f"skipped_unsupported={len(self.skipped_unsupported)} "
            f"skipped_unchanged={len(self.skipped_unchanged)} "
            f"total_chunks={self.total_chunks}"
        )


def _is_ignored(rel: Path) -> bool:
    """Hidden files/folders (.git, .DS_Store) and Office temp files (~$x.docx)."""
    return any(part.startswith(".") for part in rel.parts) or rel.name.startswith("~$")


def discover_files(root: Path, recursive: bool = True) -> tuple[list[Path], list[str]]:
    """Return (supported files, unsupported files as relative paths), both sorted."""
    candidates = root.rglob("*") if recursive else root.glob("*")
    supported: list[Path] = []
    unsupported: list[str] = []
    for p in sorted(candidates):
        rel = p.relative_to(root)
        if not p.is_file() or _is_ignored(rel):
            continue
        if p.suffix.lower() in LOADERS:
            supported.append(p)
        else:
            unsupported.append(rel.as_posix())
    return supported, unsupported


class Manifest:
    """
    Tiny JSON record of already-ingested files: source -> {doc_id, mtime_ns, size}.
    Lets re-runs skip unchanged files by comparing mtime and size (no re-hashing).
    """

    def __init__(self, path: Path | None):
        self.path = path
        self.entries: dict[str, dict] = {}
        if path and path.is_file():
            self.entries = json.loads(path.read_text())

    @staticmethod
    def _stamp(file: Path) -> dict:
        st = file.stat()
        return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}

    def is_unchanged(self, source: str, file: Path) -> bool:
        entry = self.entries.get(source)
        return bool(entry) and all(entry.get(k) == v for k, v in self._stamp(file).items())

    def record(self, source: str, file: Path, doc_id: str) -> None:
        self.entries[source] = {"doc_id": doc_id, **self._stamp(file)}

    def save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.entries, indent=2, sort_keys=True))


def process_directory(
    root: str,
    recursive: bool = True,
    fail_fast: bool = False,
    manifest_path: str | None = None,
    on_result: Callable[[IngestionResult], None] | None = None,
    force: bool = False,
) -> BatchResult:
    """
    Run `process_file` on every supported file under `root`.

    - One bad file is logged and recorded in `failed`; the batch continues
      (unless `fail_fast=True`, which re-raises the first error).
    - With `manifest_path`, files whose mtime and size are unchanged since the
      last successful run are skipped (`force=True` re-processes them anyway).
    - `on_result` is called per file as soon as it is chunked: this is where the
      embed -> store stage plugs in. When given, chunks are dropped from the
      result afterwards so a big folder doesn't sit in memory.
    """
    setup_observability()  # no-op if already configured
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(root)

    files, unsupported = discover_files(root_path, recursive)
    batch = BatchResult(skipped_unsupported=unsupported)
    manifest = Manifest(Path(manifest_path) if manifest_path else None)

    with logfire.span("ingest directory", root=str(root_path), files=len(files)):
        try:
            for i, file in enumerate(files, 1):
                source = file.relative_to(root_path).as_posix()
                if not force and manifest.is_unchanged(source, file):
                    batch.skipped_unchanged.append(source)
                    logfire.info("skipped unchanged file", source=source)
                    continue
                try:
                    result = process_file(str(file), root=root_path, on_result=on_result)
                    manifest.record(source, file, result.doc_id)
                    batch.succeeded.append(result)
                    logfire.info("progress", done=i, total=len(files), source=source)
                except Exception as exc:
                    logfire.error("file failed", source=source, error=str(exc))
                    batch.failed.append((source, f"{type(exc).__name__}: {exc}"))
                    if fail_fast:
                        raise
        finally:
            manifest.save()  # keep progress even on fail-fast / Ctrl-C

        logfire.info("directory ingestion complete", summary=batch.summary())
    return batch


def process_path(path: str, **kwargs) -> BatchResult:
    """
    Single entrypoint: a file path ingests just that file; a folder path
    ingests every supported file inside it. Always returns a BatchResult.
    """
    p = Path(path)
    if p.is_dir():
        return process_directory(path, **kwargs)
    if p.is_file():
        batch = BatchResult()
        try:
            batch.succeeded.append(process_file(path, on_result=kwargs.get("on_result")))
        except Exception as exc:
            if kwargs.get("fail_fast"):
                raise
            batch.failed.append((p.name, f"{type(exc).__name__}: {exc}"))
        return batch
    raise FileNotFoundError(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a file or a folder of files.")
    parser.add_argument("path", help="file or folder")
    parser.add_argument("--no-recursive", action="store_true", help="folder: top level only")
    parser.add_argument("--fail-fast", action="store_true", help="stop at the first error")
    parser.add_argument("--store", action="store_true", help="embed and write to Qdrant (default: dry run, chunk only)")
    parser.add_argument("--force", action="store_true", help="folder: re-process files even if unchanged")
    parser.add_argument("--manifest", default=".ingest_manifest.json",
                        help="folder + --store: JSON file used to skip unchanged files (default: %(default)s)")
    args = parser.parse_args()

    setup_observability("rag-ingestion")

    opts: dict = {"fail_fast": args.fail_fast}
    if args.store:
        opts["on_result"] = make_store_callback()
    if Path(args.path).is_dir():
        opts.update(recursive=not args.no_recursive, force=args.force)
        if args.store:  # the manifest means "stored", so a dry run must not write it
            opts["manifest_path"] = args.manifest

    batch = process_path(args.path, **opts)
    print(batch.summary())
    for source, error in batch.failed:
        print(f"FAILED {source}: {error}")
