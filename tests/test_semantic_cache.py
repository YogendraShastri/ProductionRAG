"""
Semantic cache tests. They need a Redis Stack server (docker compose up -d redis);
they are skipped when none is reachable at TEST_REDIS_URL. RediSearch only works in db 0,
so the fixture removes only the test index and its keys (dim 4), never the whole database.
"""

import os

import pytest
from redis import Redis

from app.agents.nodes import cache as cache_nodes
from app.agents.state import AgentState, SourceChunk
from app.cache.semantic_cache import SemanticCache, build_namespace, key_terms
from app.guardrails import NOT_IN_KB

TEST_REDIS_URL = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/0")
DIM = 4


@pytest.fixture
def redis_client():
    client = Redis.from_url(TEST_REDIS_URL)
    try:
        client.ping()
    except Exception:
        pytest.skip("Redis Stack not reachable; run: docker compose up -d redis")
    _clean(client)
    yield client
    _clean(client)


def _clean(client: Redis) -> None:
    """Remove only the test index (dim 4) and its keys."""
    try:
        client.ft(f"semcache_idx_{DIM}").dropindex(delete_documents=False)
    except Exception:
        pass  # index not there yet
    for key in client.scan_iter(f"semcache:{DIM}:*"):
        client.delete(key)


def make_cache(ns="aaaa", threshold=0.92, ttl_s=3600) -> SemanticCache:
    return SemanticCache(TEST_REDIS_URL, dim=DIM, namespace=ns, threshold=threshold, ttl_s=ttl_s)


def test_miss_on_empty_cache(redis_client):
    assert make_cache().get([1.0, 0.0, 0.0, 0.0], "what is the fee?") is None


def test_identical_question_hits(redis_client):
    cache = make_cache()
    cache.set([1.0, 0.0, 0.0, 0.0], "what is the fee?", {"answer": "A"})
    payload, similarity, question = cache.get([1.0, 0.0, 0.0, 0.0], "what is the fee?")
    assert payload == {"answer": "A"}
    assert similarity == pytest.approx(1.0, abs=1e-4)
    assert question == "what is the fee?"


def test_similar_question_hits_and_unrelated_misses(redis_client):
    cache = make_cache(threshold=0.92)
    cache.set([1.0, 0.0, 0.0, 0.0], "what is the fee?", {"answer": "A"})
    # cosine similarity ~0.99: a paraphrase-level match
    assert cache.get([1.0, 0.05, 0.0, 0.0], "what is the fee?") is not None
    # orthogonal vector: similarity 0, must miss
    assert cache.get([0.0, 1.0, 0.0, 0.0], "what is the fee?") is None


def test_threshold_is_respected(redis_client):
    cache = make_cache(threshold=0.99)
    cache.set([1.0, 0.0, 0.0, 0.0], "q", {"answer": "A"})
    # similarity ~0.97, below 0.99 threshold
    assert cache.get([1.0, 0.25, 0.0, 0.0], "what is the fee?") is None


def test_namespaces_are_isolated(redis_client):
    make_cache(ns="aaaa").set([1.0, 0.0, 0.0, 0.0], "q", {"answer": "A"})
    assert make_cache(ns="bbbb").get([1.0, 0.0, 0.0, 0.0], "what is the fee?") is None


def test_entries_expire(redis_client):
    cache = make_cache(ttl_s=3600)
    cache.set([1.0, 0.0, 0.0, 0.0], "q", {"answer": "A"})
    keys = list(redis_client.scan_iter(f"semcache:{DIM}:*"))
    assert len(keys) == 1
    assert 0 < redis_client.ttl(keys[0]) <= 3600


def test_index_is_created_once_and_reused(redis_client):
    make_cache().set([1.0, 0.0, 0.0, 0.0], "what is the fee?", {"answer": "A"})
    # A second instance (another worker) must reuse the existing index, not fail.
    other = make_cache()
    assert other.get([1.0, 0.0, 0.0, 0.0], "what is the fee?") is not None


def test_wrong_dimension_is_rejected(redis_client):
    with pytest.raises(ValueError):
        make_cache().get([1.0, 0.0], "what is the fee?")


def test_different_product_name_misses_even_with_similar_vectors(redis_client):
    # Real Gemini similarity for these two was 0.925, above the threshold: the wording check must reject it.
    cache = make_cache(threshold=0.92)
    cache.set([1.0, 0.0, 0.0, 0.0], "annual fee of the Novo Gold card?", {"answer": "gold"})
    assert cache.get([1.0, 0.0, 0.0, 0.0], "annual fee of the Novo Platinum card?") is None
    assert cache.get([1.0, 0.0, 0.0, 0.0], "annual fee of the Novo Gold card?") is not None


def test_negation_misses(redis_client):
    cache = make_cache(threshold=0.92)
    cache.set([1.0, 0.0, 0.0, 0.0], "does the card have an annual fee?", {"answer": "yes"})
    assert cache.get([1.0, 0.0, 0.0, 0.0], "does the card have no annual fee?") is None


def test_wording_check_finds_match_behind_a_closer_wrong_neighbour(redis_client):
    cache = make_cache(threshold=0.92)
    cache.set([1.0, 0.0, 0.0, 0.0], "annual fee of the Novo Gold card?", {"answer": "gold"})
    cache.set([1.0, 0.02, 0.0, 0.0], "annual fee of the Novo Platinum card?", {"answer": "platinum"})
    hit = cache.get([1.0, 0.03, 0.0, 0.0], "annual fee of the Novo Gold card?")
    assert hit is not None and hit[0] == {"answer": "gold"}


def test_key_terms_ignore_filler_words():
    assert key_terms("what's the fee?") == key_terms("What is the fee")
    assert key_terms("Novo Gold") != key_terms("Novo Platinum")
    assert key_terms("has an annual fee") != key_terms("has no annual fee")


def test_build_namespace_changes_with_config():
    a = build_namespace("gemini-embedding-2", 3072, "novo-chat")
    assert a == build_namespace("gemini-embedding-2", 3072, "novo-chat")
    assert a != build_namespace("gemini-embedding-2", 1536, "novo-chat")
    assert a != build_namespace("gemini-embedding-2", 3072, "other-chat")
    assert all(c in "0123456789abcdef" for c in a)  # safe as a RediSearch TAG value


# --- graph nodes: the LLM steps must be skipped on a hit ---


class FakeCache:
    """In-memory stand-in with the same interface as SemanticCache."""

    def __init__(self):
        self.entries = []

    def get(self, vector, question):
        for vec, payload, matched in self.entries:
            if vec == vector:
                return payload, 1.0, matched
        return None

    def set(self, vector, question, payload):
        self.entries.append((vector, payload, question))


@pytest.fixture
def fake_cache(monkeypatch):
    cache = FakeCache()
    monkeypatch.setattr(cache_nodes, "get_semantic_cache", lambda: cache)
    monkeypatch.setattr(cache_nodes, "embed_query", lambda q: [float(len(q)), 1.0, 0.0, 0.0])
    return cache


def first_turn_state(question: str) -> AgentState:
    return AgentState(messages=[{"role": "user", "content": question}], current_query=question, plan=["Start"])


def technical_answer_state(question: str, answer: str, vector: list[float]) -> AgentState:
    return AgentState(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        current_query="search term",
        documents=["CONTENT: fee is 5 percent"],
        sources=[SourceChunk(source="fees.pdf", content="fee is 5 percent", score=0.9)],
        final_answer=answer,
        query_vector=vector,
    )


def test_miss_then_store_then_hit(fake_cache):
    question = "what is the fee?"
    lookup = cache_nodes.cache_lookup_node(first_turn_state(question))
    assert lookup.get("final_answer") in (None, "")  # miss: graph goes on to the planner
    vector = lookup["query_vector"]
    assert vector

    cache_nodes.cache_store_node(technical_answer_state(question, "It is 5 percent.", vector))
    assert len(fake_cache.entries) == 1

    hit = cache_nodes.cache_lookup_node(first_turn_state(question))
    assert hit["final_answer"] == "It is 5 percent."
    assert hit["messages"] == [{"role": "assistant", "content": "It is 5 percent."}]
    assert hit["sources"][0].source == "fees.pdf"
    assert hit["query_vector"] == []


def test_follow_up_turns_are_not_looked_up(fake_cache):
    state = AgentState(
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "what about its fee?"},
        ],
        current_query="what about its fee?",
    )
    assert cache_nodes.cache_lookup_node(state) == {}


def test_not_in_kb_answers_are_not_stored(fake_cache):
    state = technical_answer_state("unknown thing?", NOT_IN_KB, [9.0, 1.0, 0.0, 0.0])
    cache_nodes.cache_store_node(state)
    assert fake_cache.entries == []


def test_conversational_answers_are_not_stored(fake_cache):
    state = technical_answer_state("hi", "Hello!", [2.0, 1.0, 0.0, 0.0])
    state.current_query = "CONVERSATIONAL"
    cache_nodes.cache_store_node(state)
    assert fake_cache.entries == []


def test_lookup_fails_open_when_embedding_fails(fake_cache, monkeypatch):
    def boom(_):
        raise RuntimeError("gemini down")

    monkeypatch.setattr(cache_nodes, "embed_query", boom)
    assert cache_nodes.cache_lookup_node(first_turn_state("q")) == {}


def test_lookup_fails_open_when_redis_fails(fake_cache, monkeypatch):
    class Broken:
        def get(self, _):
            raise ConnectionError("redis down")

    monkeypatch.setattr(cache_nodes, "get_semantic_cache", lambda: Broken())
    result = cache_nodes.cache_lookup_node(first_turn_state("q"))
    assert "final_answer" not in result
    assert result["query_vector"]  # kept so the store step can still try later
