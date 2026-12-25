import os
from dotenv import load_dotenv
from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse
from app.observability import setup_observability
from app.agents.graph import rag_agent
from app.agents.state import initial_state
from pydantic import BaseModel
from typing import Optional
import logfire

load_dotenv()
setup_observability()

app = FastAPI(title="Enterprise Agentic RAG API")

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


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
