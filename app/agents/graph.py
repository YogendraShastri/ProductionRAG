from langgraph.graph import StateGraph, END
from app.agents.checkpointer import build_checkpointer
from app.agents.state import AgentState
from app.agents.nodes.input_guard import input_guard_node
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("input_guard", input_guard_node)
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
def route_input_guard(state: AgentState):
    """A blocked input already has its refusal as the final answer, so the run ends."""
    if state.final_answer:
        return END
    return "planner"

def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state.current_query == "CONVERSATIONAL":
        return "responder"
    return "retriever"

workflow.set_entry_point("input_guard")

workflow.add_conditional_edges(
    "input_guard",
    route_input_guard,
    {
        "planner": "planner",
        END: END,
    }
)


# Conditional Edge: Planner -> Router -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder"
    }
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# --- MEMORY ---
# The checkpointer stores each conversation by 'thread_id': Postgres when
# CHAT_DATABASE_URL is set, otherwise in memory.
checkpointer = build_checkpointer()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)

