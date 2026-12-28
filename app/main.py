import os
from dotenv import load_dotenv
from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse
from app.observability import setup_observability
from app.agents.graph import rag_agent
from app.agents.state import initial_state
from pydantic import BaseModel, Field
import logfire

load_dotenv()
setup_observability()

app = FastAPI(title="Enterprise Agentic RAG API")

class QueryRequest(BaseModel):
    q: str
    # Required: with persistent storage, a shared default would write every
    # caller into one permanent conversation.
    thread_id: str = Field(min_length=1, max_length=128)


UI_URL = os.getenv("UI_URL", "http://localhost:8501")


@app.get("/")
def home():
    """Home page: send visitors to the Streamlit chat UI."""
    return RedirectResponse(url=UI_URL)


@app.get("/health")
def health():
    return {"message": "Enterprise LangGraph RAG API is live."}

@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}

@app.get("/history/{thread_id}")
def history(thread_id: str):
    """
    The saved conversation for a thread, oldest first. Empty if the thread is new.
    The UI calls this on load, so a page refresh shows the previous messages.
    """
    snapshot = rag_agent.get_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    messages = values.get("messages", []) if isinstance(values, dict) else getattr(values, "messages", [])
    return {"thread_id": thread_id, "messages": messages}

@app.post('/query')
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id

    state = initial_state(q)

    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Run the graph synchronously to preserve Logfire context variables
        final_output = rag_agent.invoke(state, config=config)
        
        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }
