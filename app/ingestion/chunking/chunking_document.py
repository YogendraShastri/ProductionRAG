import uuid

import logfire
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Fixed namespace so chunk IDs are stable across runs and machines.
_CHUNK_NAMESPACE = uuid.UUID("6f1d1c52-3c1e-4a57-9a53-0d6c5f7b2a10")


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic UUID for a chunk (valid as a Qdrant point ID)."""
    return str(uuid.uuid5(_CHUNK_NAMESPACE, f"{doc_id}:{chunk_index}"))


def chunk_documents(
    docs: list[Document],
    doc_id: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 300,
) -> list[Document]:
    """
    Split loader output into chunks, keeping each page's metadata (source, page, ...).

    Tries paragraphs first, then lines, sentences, words, and finally characters,
    so chunks stay coherent and never exceed `chunk_size` characters.

    Every chunk gets `doc_id`, `chunk_index` and a deterministic `chunk_id`, so
    re-ingesting the same file produces the same IDs (upsert, not duplicate).
    """
    with logfire.span("document chunking", doc_id=doc_id, num_docs=len(docs)):
        docs = [d for d in docs if d.page_content.strip()]
        if not docs:
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)

        for index, chunk in enumerate(chunks):
            chunk.metadata["doc_id"] = doc_id
            chunk.metadata["chunk_index"] = index
            chunk.metadata["chunk_id"] = make_chunk_id(doc_id, index)

        logfire.info("chunking complete", doc_id=doc_id, num_chunks=len(chunks))
        return chunks
