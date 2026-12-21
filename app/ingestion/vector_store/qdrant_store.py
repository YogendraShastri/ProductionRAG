import logfire
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from app.config import Settings

_UPSERT_BATCH = 64
_INDEXED_FIELDS = ("doc_id", "source")


def get_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key.get_secret_value())


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    """
    Make sure the collection exists with the right vector size, plus keyword
    indexes on `doc_id` and `source` (needed for fast delete/filter by document).
    Refuses to continue if an existing collection has a different vector size.
    """
    name = settings.qdrant_collection
    if client.collection_exists(name):
        vectors = client.get_collection(name).config.params.vectors
        # The unnamed (default) vector comes back either as VectorParams or as
        # {"": VectorParams}, depending on client/server version.
        if isinstance(vectors, dict):
            vectors = vectors.get("")
        size = vectors.size if isinstance(vectors, models.VectorParams) else None
        if size is None:
            raise RuntimeError(
                f"Collection '{name}' has no default (unnamed) vector; "
                "the store writes unnamed vectors"
            )
        if size != settings.embedding_dim:
            raise RuntimeError(
                f"Collection '{name}' has vector size {size}, "
                f"but embedding_dim is {settings.embedding_dim}"
            )
    else:
        client.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=settings.embedding_dim, distance=models.Distance.COSINE
            ),
        )
        logfire.info("collection created", collection=name, dim=settings.embedding_dim)

    for field in _INDEXED_FIELDS:  # idempotent
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def upsert_document(
    client: QdrantClient,
    settings: Settings,
    source: str,
    doc_id: str,
    chunks: list[Document],
    vectors: list[list[float]],
) -> None:
    """
    Store one document's chunks.

    1. Upsert the new points (IDs are deterministic, so re-ingesting the same
       content overwrites in place).
    2. Then delete points with the same `source` but a different `doc_id`, i.e.
       leftovers of an earlier version of this file. Doing this *after* the
       upsert means a crash never leaves the document with no vectors at all.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    name = settings.qdrant_collection

    with logfire.span("qdrant upsert", source=source, points=len(chunks)):
        points = [
            models.PointStruct(
                id=chunk.metadata["chunk_id"],
                vector=vector,
                payload={
                    **chunk.metadata,
                    "text": chunk.page_content,
                    "embedding_model": settings.embedding_model,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        for i in range(0, len(points), _UPSERT_BATCH):
            client.upsert(name, points=points[i : i + _UPSERT_BATCH], wait=True)

        client.delete(
            name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))],
                    must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))],
                )
            ),
            wait=True,
        )
