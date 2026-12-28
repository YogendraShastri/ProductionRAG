import logfire

from app.agents.state import AgentState
from app.guardrails import check_input


def input_guard_node(state: AgentState) -> dict:
    """
    Runs the input rails on the user's message before any LLM or retrieval call.
    If a rail blocks it, the graph ends here with the refusal as the answer.
    """
    with logfire.span("Input guardrails"):
        allowed, text = check_input(state.current_query)

    if allowed:
        return {"status": "Input passed guardrails.", "plan": state.plan + ["Input guardrails: passed"]}
    return {
        "final_answer": text,
        "status": "Blocked by input guardrails.",
        "plan": state.plan + ["Input guardrails: blocked"],
        "messages": [{"role": "assistant", "content": text}],
    }
