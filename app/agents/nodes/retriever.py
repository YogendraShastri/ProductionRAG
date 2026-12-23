import logfire

from app.agents.state import AgentState, SourceChunk
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents

CANDIDATES = 15  # vector hits before reranking
TOP_N = 5  # chunks kept for the answer


def retrieve_node(state: AgentState) -> dict:
    """Vector search for candidates, then reranking down to the top chunks (with their sources)."""
    query = state.current_query

    with logfire.span("Knowledge Retrieval", query=query):
        candidates = search_enterprise_knowledge(query, limit=CANDIDATES)
        logfire.info("Retrieved candidates", count=len(candidates))

        # Reranking returns text only; map it back to the candidate to keep source and score.
        by_text: dict[str, dict] = {}
        for c in candidates:
            by_text.setdefault(c["content"], c)
        reranked = rerank_documents(query, [c["content"] for c in candidates], top_n=TOP_N)
        kept = [by_text[text] for text in reranked if text in by_text]

    return {
        "documents": [f"CONTENT: {c['content']}" for c in kept],
        "sources": [SourceChunk(source=c["source"], content=c["content"], score=c["score"]) for c in kept],
        "status": "Found technical context.",
        "plan": state.plan + ["Context Retrieved"],
    }
