"""
Semantic cache nodes. The lookup runs before the planner; the store runs after the responder.

Only first-turn questions use the cache. A follow-up ("what about its fee?") depends on
the conversation, so its answer is not reusable by another user asking the same thing.
Any Redis or embedding failure is logged and the normal path runs (fail open).
"""

import logfire

from app.agents.state import AgentState, SourceChunk
from app.cache.semantic_cache import get_semantic_cache
from app.guardrails import NOT_IN_KB, PII_REFUSAL, REFUSAL
from app.ingestion.embedding.embed_chunks import embed_query

CONVERSATIONAL = "CONVERSATIONAL"
NOT_CACHEABLE_ANSWERS = {NOT_IN_KB, REFUSAL, PII_REFUSAL}


def cache_lookup_node(state: AgentState) -> dict:
    """Returns the cached answer as the final answer on a hit; otherwise keeps the vector for the store."""
    cache = get_semantic_cache()
    if cache is None or len(state.messages) > 1:
        return {}

    try:
        vector = embed_query(state.current_query)
    except Exception as exc:
        logfire.warn("semantic cache skipped: embedding failed", error_type=type(exc).__name__)
        return {}

    try:
        found = cache.get(vector, state.current_query)
    except Exception as exc:
        logfire.warn("semantic cache lookup failed; answering normally", error_type=type(exc).__name__)
        return {"query_vector": vector}

    if found is None:
        return {"query_vector": vector, "plan": state.plan + ["Semantic cache: miss"]}

    payload, similarity, matched_question = found
    logfire.info("semantic cache hit", similarity=round(similarity, 4), matched_question=matched_question)
    return {
        "final_answer": payload["answer"],
        "documents": payload["documents"],
        "sources": [SourceChunk(**s) for s in payload["sources"]],
        "status": "Answer served from cache.",
        "plan": state.plan + [f"Semantic cache: hit (similarity {similarity:.3f})"],
        "messages": [{"role": "assistant", "content": payload["answer"]}],
        "query_vector": [],
    }


def cache_store_node(state: AgentState) -> dict:
    """Stores a grounded technical answer for reuse. Always clears the vector."""
    vector = state.query_vector
    if not vector:
        return {}

    cache = get_semantic_cache()
    answer = state.final_answer
    if (
        cache is not None
        and state.current_query != CONVERSATIONAL
        and state.documents
        and answer
        and answer not in NOT_CACHEABLE_ANSWERS
    ):
        question = next(m["content"] for m in reversed(state.messages) if m["role"] == "user")
        try:
            cache.set(
                vector,
                question,
                {
                    "answer": answer,
                    "documents": state.documents,
                    "sources": [s.model_dump() for s in state.sources],
                },
            )
        except Exception as exc:
            logfire.warn("semantic cache store failed", error_type=type(exc).__name__)

    return {"query_vector": []}
