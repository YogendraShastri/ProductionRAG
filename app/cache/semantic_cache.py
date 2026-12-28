"""
Semantic answer cache in Redis Stack.

Each cached entry is a question's embedding plus its answer. A new question whose
embedding is close enough (cosine similarity >= SEMANTIC_CACHE_THRESHOLD) to a cached
one gets the cached answer, and the LLM is not called.

Entries are scoped by a namespace built from the embedding model, the vector size and
the chat model, so answers from one configuration are never served to another.
The graph decides what is cacheable (see app/agents/nodes/cache.py).
"""

import array
import hashlib
import json
import re
import uuid
from functools import lru_cache

from redis import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.config import get_settings

# Bump when prompts or the answer pipeline change, so old answers are not served.
CACHE_VERSION = "2"
_CANDIDATES = 5  # nearest entries checked for a wording match


def _pack(vector: list[float]) -> bytes:
    """Float32 bytes, the format RediSearch expects for a VECTOR field."""
    return array.array("f", vector).tobytes()


# Words that do not change what a question asks. Negations ("not", "no") are deliberately
# absent: "has an annual fee" and "has no annual fee" must not match.
_STOPWORDS = frozenset(
    "a an the is are was be of to in on at for by with and or it its this that these those "
    "what whats which who how do does i me my we you your can could would should please s".split()
)


def key_terms(question: str) -> str:
    """Content words of a question, sorted. Two questions must share these to be the same question."""
    words = set(re.findall(r"[a-z0-9]+", question.lower())) - _STOPWORDS
    return " ".join(sorted(words))


def build_namespace(embedding_model: str, embedding_dim: int, chat_model: str) -> str:
    """Short, tag-safe (hex only) id for one answer configuration."""
    raw = f"v{CACHE_VERSION}|{embedding_model}|{embedding_dim}|{chat_model}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class SemanticCache:
    def __init__(self, redis_url: str, dim: int, namespace: str, threshold: float, ttl_s: int):
        if not namespace or any(c not in "0123456789abcdef" for c in namespace):
            raise ValueError("namespace must be a non-empty hex string (see build_namespace)")
        self._redis = Redis.from_url(redis_url)
        self._dim = dim
        self._index = f"semcache_idx_{dim}"
        self._key_prefix = f"semcache:{dim}:"  # per dimension, so sizes never mix
        self._ns = namespace
        self._max_distance = 1.0 - threshold  # RediSearch COSINE returns a distance
        self._ttl = ttl_s
        self._index_ready = False

    def _ensure_index(self) -> None:
        if self._index_ready:
            return
        try:
            self._redis.ft(self._index).info()
        except ResponseError:
            try:
                self._redis.ft(self._index).create_index(
                    [
                        TagField("ns"),
                        VectorField(
                            "vec",
                            "HNSW",
                            {"TYPE": "FLOAT32", "DIM": self._dim, "DISTANCE_METRIC": "COSINE"},
                        ),
                    ],
                    definition=IndexDefinition(prefix=[self._key_prefix], index_type=IndexType.HASH),
                )
            except ResponseError as exc:
                # Another worker may have created it between our check and create.
                if "already exists" not in str(exc).lower():
                    raise
        self._index_ready = True

    def get(self, vector: list[float], question: str) -> tuple[dict, float, str] | None:
        """
        Best cached entry for this question: (payload, similarity, matched question), or None.

        A hit needs both: similarity >= threshold, and the same content words (key_terms).
        Embeddings alone confuse "Novo Gold card" with "Novo Platinum card" (similar meaning,
        different product), so the wording check is what prevents a wrong answer.
        """
        if len(vector) != self._dim:
            raise ValueError(f"Expected a {self._dim}-dim vector, got {len(vector)}")
        self._ensure_index()
        query = (
            Query(f"(@ns:{{{self._ns}}})=>[KNN {_CANDIDATES} @vec $vec AS dist]")
            .sort_by("dist")
            .return_fields("dist", "question", "data")
            .paging(0, _CANDIDATES)
            .dialect(2)
        )
        result = self._redis.ft(self._index).search(query, query_params={"vec": _pack(vector)})
        wanted = key_terms(question)
        for doc in result.docs:
            distance = float(doc.dist)
            if distance > self._max_distance:
                break  # results are sorted by distance, so the rest are further away
            if key_terms(doc.question) == wanted:
                return json.loads(doc.data), 1.0 - distance, doc.question
        return None

    def set(self, vector: list[float], question: str, payload: dict) -> None:
        if len(vector) != self._dim:
            raise ValueError(f"Expected a {self._dim}-dim vector, got {len(vector)}")
        self._ensure_index()
        key = f"{self._key_prefix}{uuid.uuid4().hex}"
        pipe = self._redis.pipeline()
        pipe.hset(
            key,
            mapping={
                "ns": self._ns,
                "vec": _pack(vector),
                "question": question,
                "data": json.dumps(payload),
            },
        )
        pipe.expire(key, self._ttl)
        pipe.execute()


@lru_cache
def get_semantic_cache() -> SemanticCache | None:
    """The shared cache, or None when it is disabled or no REDIS_URL is set."""
    settings = get_settings()
    if not settings.semantic_cache_enabled or not settings.redis_url:
        return None
    return SemanticCache(
        redis_url=settings.redis_url,
        dim=settings.embedding_dim,
        namespace=build_namespace(settings.embedding_model, settings.embedding_dim, settings.litellm_chat_model),
        threshold=settings.semantic_cache_threshold,
        ttl_s=settings.semantic_cache_ttl_s,
    )
