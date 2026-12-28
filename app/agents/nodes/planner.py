import logfire

from app.agents.state import AgentState
from app.llm import get_chat_model

CONVERSATIONAL = "CONVERSATIONAL"


def _render_history(messages: list[dict]) -> tuple[str, str]:
    """Returns (history before the latest message, latest user message)."""
    history = "".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n" for m in messages[:-1]
    )
    latest = messages[-1]["content"] if messages else ""
    return history, latest


def planner_node(state: AgentState) -> dict:
    """Decides whether the latest message needs a knowledge-base search or can be answered from memory."""
    history, user_message = _render_history(state.messages)
    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{user_message}"

    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question or query questions about NOVO specifically, like banking credit cards terms specific to novo.
    3. also reply in terms of novo products.

    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    with logfire.span("Planner Decision"):
        decision = get_chat_model().invoke(prompt).content.strip()
        # Models often add quotes, a trailing period or different casing. Normalize only
        # for the routing check; the search query keeps the model's original text.
        route = decision.strip(" \t\n'\".").upper()
        logfire.info("Intent identified", route=route)

    if route == CONVERSATIONAL:
        return {
            "current_query": CONVERSATIONAL,
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
