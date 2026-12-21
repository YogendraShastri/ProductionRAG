import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import logfire
from langchain_core.documents import Document

from app.ingestion.chunking.chunking_document import chunk_documents
from app.ingestion.loaders.html_loader import parse_html
from app.ingestion.loaders.office_loader import parse_office
from app.ingestion.loaders.pdf_loader import parse_pdf
from app.ingestion.loaders.text_loader import parse_text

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


def process_file(file_path: str) -> IngestionResult:
    """
    Run the ingestion chain for one file: load -> chunk.
    (embed -> store are added once the providers are chosen.)
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(file_path)

    with logfire.span("ingest file", filename=path.name):
        doc_id = file_hash(path)
        docs = load_file(str(path))

        for d in docs:
            d.metadata["source"] = path.name
            d.metadata["doc_id"] = doc_id

        chunks = chunk_documents(docs, doc_id=doc_id)
        logfire.info("ingestion complete", doc_id=doc_id, pages=len(docs), chunks=len(chunks))
        return IngestionResult(
            doc_id=doc_id,
            source=path.name,
            num_pages=len(docs),
            num_chunks=len(chunks),
            chunks=chunks,
        )


if __name__ == "__main__":
    import sys

    result = process_file(sys.argv[1])
    print(result)
    if result.chunks:
        print(result.chunks[0].metadata)
