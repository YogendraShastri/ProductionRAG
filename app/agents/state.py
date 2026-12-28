import operator
from typing import Annotated

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    """One retrieved chunk, kept so the API can show where an answer came from."""

    source: str
    content: str
    score: float


class AgentState(BaseModel):
    """
    Shared graph state, read with attribute access (state.messages).

    `messages` uses a reducer: each node's returned messages are appended to the
    history instead of replacing it. Other fields are replaced by the node that sets them.
    """

    messages: Annotated[list[dict], operator.add] = Field(
        default_factory=list, description="conversation history: {'role': 'user'|'assistant', 'content': str}"
    )
    current_query: str = Field(default="", description="user question, or the planner's search query / 'CONVERSATIONAL'")
    documents: list[str] = Field(default_factory=list, description="reranked context chunks, formatted for the prompt")
    sources: list[SourceChunk] = Field(default_factory=list, description="the same chunks with source and score")
    plan: list[str] = Field(default_factory=list, description="execution trace returned to the caller")
    status: str = Field(default="", description="human-readable progress message")
    final_answer: str = Field(default="", description="answer returned to the caller")
    query_vector: list[float] = Field(
        default_factory=list,
        description="embedding of the question, kept only between the cache lookup and the cache store",
    )


def initial_state(query: str) -> dict:
    """
    Input for one request. Sets every field: LangGraph's output only contains keys that
    were written, so a field left out here can be missing from the result (for example
    `sources` on the conversational path).
    """
    return {
        "messages": [{"role": "user", "content": query}],
        "current_query": query,
        "documents": [],
        "sources": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
        "final_answer": "",
        "query_vector": [],
    }
