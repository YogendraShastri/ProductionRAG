"""
End-to-end check of the graph with the semantic cache: the second, similar question must be
answered without calling the LLM. The LLM, retrieval, guardrails and embeddings are faked.
"""

import uuid

import pytest

from app.agents import graph as graph_module
from app.agents.nodes import cache as cache_nodes
from app.agents.state import initial_state


class FakeLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        # Planner prompts ask for CONVERSATIONAL or a search query; responder prompts carry the context.
        if "Assistant Planner" in prompt:
            return type("R", (), {"content": "fee search"})()
        return type("R", (), {"content": "The fee is 5 percent."})()


class FakeCache:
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
def patched(monkeypatch):
    llm = FakeLLM()
    cache = FakeCache()

    # Input guard: allow everything.
    monkeypatch.setattr("app.agents.nodes.input_guard.check_input", lambda text: (True, text))
    # LLM used by planner and responder.
    monkeypatch.setattr("app.agents.nodes.planner.get_chat_model", lambda: llm)
    monkeypatch.setattr("app.agents.nodes.responder.get_chat_model", lambda: llm)
    # Output rails and grounding: pass.
    monkeypatch.setattr("app.agents.nodes.responder.is_grounded", lambda answer, docs: True)
    monkeypatch.setattr("app.agents.nodes.responder.check_output", lambda user, answer: (True, answer))
    # Retrieval: one chunk, returned by the reranker as-is.
    monkeypatch.setattr(
        "app.agents.nodes.retriever.search_enterprise_knowledge",
        lambda query, limit: [{"content": "The fee is 5 percent.", "source": "fees.pdf", "score": 0.9}],
    )
    monkeypatch.setattr(
        "app.agents.nodes.retriever.rerank_documents",
        lambda query, texts, top_n: texts[:top_n],
    )
    # Embeddings: a paraphrase gets the same vector here; the real similarity is checked separately.
    monkeypatch.setattr("app.agents.nodes.cache.embed_query", lambda q: [1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(cache_nodes, "get_semantic_cache", lambda: cache)
    return llm, cache


def run(question: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    return graph_module.rag_agent.invoke(initial_state(question), config=config)


def test_similar_second_question_skips_the_llm(patched):
    llm, cache = patched

    first = run("what is the fee?", str(uuid.uuid4()))
    assert first["final_answer"] == "The fee is 5 percent."
    assert llm.calls == 2  # planner + responder
    assert len(cache.entries) == 1

    calls_before = llm.calls
    second = run("what's the fee", str(uuid.uuid4()))  # new thread, similar question
    assert llm.calls == calls_before  # no LLM call at all
    assert second["final_answer"] == "The fee is 5 percent."
    assert second["status"] == "Answer served from cache."
    assert any("Semantic cache: hit" in step for step in second["plan"])
    assert second["sources"][0].source == "fees.pdf"


def test_follow_up_in_same_thread_is_not_served_from_cache(patched):
    llm, cache = patched
    thread = str(uuid.uuid4())
    run("what is the fee?", thread)
    calls_before = llm.calls
    run("and for business accounts?", thread)  # second turn: no lookup, normal path
    assert llm.calls > calls_before
