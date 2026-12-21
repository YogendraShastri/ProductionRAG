import time

import logfire
from google import genai
from google.genai import errors, types
from langchain_core.documents import Document

from app.config import Settings, get_settings

_MAX_RETRIES = 5
_RETRYABLE = {429, 500, 502, 503, 504}


def format_document(chunk: Document) -> str:
    """
    gemini-embedding-2 has no `task_type`; the task is given as a text prefix.
    Documents use `title: {title} | text: {content}` (title "none" if unknown).
    """
    title = chunk.metadata.get("title") or "none"
    return f"title: {title} | text: {chunk.page_content}"


def format_query(query: str) -> str:
    """Query-side prefix that pairs with `format_document` for retrieval."""
    return f"task: search result | query: {query}"


def _embed_batch(
    client: genai.Client, texts: list[str], model: str, dim: int
) -> list[list[float]]:
    # A plain list of strings is aggregated into ONE vector by this model, so
    # each text must be wrapped in its own Content to get one vector per text.
    contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
    config = types.EmbedContentConfig(output_dimensionality=dim)

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.models.embed_content(model=model, contents=contents, config=config)
            break
        except errors.APIError as exc:
            if exc.code not in _RETRYABLE or attempt == _MAX_RETRIES - 1:
                raise
            delay = 2**attempt
            logfire.warn("embedding retry", code=exc.code, attempt=attempt + 1, delay_s=delay)
            time.sleep(delay)

    vectors = [list(e.values) for e in response.embeddings or []]
    if len(vectors) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
    if any(len(v) != dim for v in vectors):
        raise RuntimeError(f"Embedding dimension mismatch (expected {dim})")
    return vectors


def _client(settings: Settings) -> genai.Client:
    if settings.gemini_api_key is None:
        raise RuntimeError("GEMINI_API_KEY is required for embedding")
    return genai.Client(api_key=settings.gemini_api_key.get_secret_value())


def embed_chunks(chunks: list[Document], settings: Settings | None = None) -> list[list[float]]:
    """Embed chunks in batches; returns one vector per chunk, in order."""
    settings = settings or get_settings()
    if not chunks:
        return []

    with logfire.span("embed chunks", model=settings.embedding_model, count=len(chunks)):
        client = _client(settings)
        texts = [format_document(c) for c in chunks]
        size = settings.embedding_batch_size
        vectors: list[list[float]] = []
        for i in range(0, len(texts), size):
            vectors.extend(
                _embed_batch(client, texts[i : i + size], settings.embedding_model, settings.embedding_dim)
            )
        return vectors


def embed_query(query: str, settings: Settings | None = None) -> list[float]:
    """Embed a search query (used by the retrieval side later)."""
    settings = settings or get_settings()
    return _embed_batch(
        _client(settings), [format_query(query)], settings.embedding_model, settings.embedding_dim
    )[0]
