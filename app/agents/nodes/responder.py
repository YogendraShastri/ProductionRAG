import logfire

from app.agents.state import AgentState
from app.guardrails import NOT_IN_KB, check_output, is_grounded
from app.llm import get_chat_model

MAX_CONTEXT_CHARS = 25000
CONVERSATIONAL = "CONVERSATIONAL"


def _render_history(messages: list[dict]) -> tuple[str, str]:
    history = "".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n" for m in messages[:-1]
    )
    latest = messages[-1]["content"] if messages else ""
    return history, latest


def _build_context(documents: list[str]) -> str:
    """Add chunks until the character budget is reached; a chunk is never cut in half."""
    context = ""
    for doc in documents:
        if len(context) + len(doc) >= MAX_CONTEXT_CHARS:
            logfire.warn("Context truncated to fit the LLM context budget")
            break
        context += doc + "\n\n"
    return context


def generate_node(state: AgentState) -> dict:
    """Writes the answer from the conversation, plus retrieved context for technical questions."""
    history, user_msg = _render_history(state.messages)

    if state.current_query == CONVERSATIONAL:
        logfire.info("Generating conversational response")
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history}

        LATEST MESSAGE:
        "{user_msg}"
        """
    else:
        logfire.info("Generating technical RAG response")
        prompt = f"""
        You are a Senior Technical Architect.
        Answer the question using the TECHNICAL CONTEXT provided.

        TECHNICAL CONTEXT:
        {_build_context(state.documents)}

        CONVERSATION HISTORY:
        {history}

        USER QUESTION:
        "{user_msg}"
        """

    with logfire.span("LLM Synthesis"):
        try:
            response = get_chat_model().invoke(prompt)
        except Exception as exc:
            logfire.error("LLM generation failed", error_type=type(exc).__name__)
            raise

    content = response.content if isinstance(response.content, str) else str(response.content)
    content = content.strip()

    # Knowledge-base rail: a technical answer must be supported by the retrieved chunks.
    if state.current_query != CONVERSATIONAL:
        if not state.documents or not is_grounded(content, state.documents):
            logfire.warn("answer not grounded in knowledge base")
            content = NOT_IN_KB

    # Output rails: content safety, topic, and PII masking.
    _, content = check_output(user_msg, content)  # on a block, returns the refusal text
    return {
        "final_answer": content,
        "status": "Answer generated.",
        "plan": state.plan + ["Synthesis: complete"],
        "messages": [{"role": "assistant", "content": content}],
    }
