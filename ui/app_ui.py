import sys
from pathlib import Path

# Streamlit puts the script's folder (ui/) on sys.path, not the project root,
# so add the root so `app.*` imports resolve however the UI is launched.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import requests
import time
import uuid
from app.observability import setup_observability
from dotenv import load_dotenv
import logfire
from app.config import get_settings
import os

# load env and logfire
load_dotenv()
setup_observability()

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

def _backend_url() -> str:
    # `or` (not a getenv default): .env may set BACKEND_URL to ""
    return (os.getenv("BACKEND_URL") or "http://localhost:8000").rstrip("/")


def _api_headers() -> dict:
    # Sent to the backend on every call. Empty when APP_API_KEY is unset (local dev).
    key = os.getenv("APP_API_KEY") or ""
    return {"X-API-Key": key} if key else {}


def _valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


def _restore_history() -> None:
    """Load the saved messages for this thread from the backend (oldest first)."""
    try:
        resp = requests.get(
            f"{_backend_url()}/history/{st.session_state.session_id}", headers=_api_headers(), timeout=10
        )
        resp.raise_for_status()
        st.session_state.messages = [
            {"role": m["role"], "content": m["content"]} for m in resp.json().get("messages", [])
        ]
        st.session_state.history_loaded = True
    except Exception as e:
        # Not marked loaded, so the next interaction tries again.
        logfire.error(f"❌ Could not load chat history: {e}")
        st.session_state.messages = []
        st.session_state.history_loaded = False
        st.warning(f"Could not load previous messages ({type(e).__name__}). Retrying on next action.")


# --- SESSION MANAGEMENT ---
# The conversation id lives in the URL (?thread=<uuid>). A page refresh keeps the
# URL, so the same conversation is reloaded from the backend instead of starting over.
if "session_id" not in st.session_state:
    url_thread = st.query_params.get("thread", "")
    st.session_state.session_id = url_thread if _valid_uuid(url_thread) else str(uuid.uuid4())
    logfire.info(f"✨ Session started: {st.session_state.session_id}")

if st.query_params.get("thread") != st.session_state.session_id:
    st.query_params["thread"] = st.session_state.session_id

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.history_loaded = False

if not st.session_state.history_loaded:
    _restore_history()

# --- SIDEBAR ---
with st.sidebar:
    st.title("🧠 Agent OS")
    st.markdown("---")
    st.success(f"Logfire working")
    st.info(f"Memory ID: {st.session_state.session_id[:8]}")

    if st.button("🗑️ Clear History & Memory", width="stretch", type="primary"):
        # A new thread starts empty. The old thread stays in Postgres, unchanged.
        logfire.warn(f"🗑️ New conversation started; previous thread: {st.session_state.session_id}")
        st.session_state.session_id = str(uuid.uuid4())
        st.query_params["thread"] = st.session_state.session_id
        st.session_state.messages = []
        st.session_state.history_loaded = True
        st.rerun()

# --- MAIN CHAT ---
st.title("🤖 Enterprise Agentic Assistant")

# Display history
for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your documentation..."):
    # START TRACE: User Interaction
    with logfire.span("💬 User Chat Interaction", user_query=prompt, session_id=st.session_state.session_id):
        
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        # Assistant Response
        with st.chat_message("assistant", avatar=AI_AVATAR):
            with st.status("🔍 Agent is thinking...", expanded=True) as status:
                try:
                    # DISTRIBUTED TRACE: Calling Backend
                    with logfire.span("📡 Calling RAG Backend"):
                        # Get backend URL from env, or default to local if not set
                        # `or` (not a getenv default): .env may set BACKEND_URL to ""
                        base_url = (os.getenv("BACKEND_URL") or "http://localhost:8000").rstrip("/")
                        url = f"{base_url}/query"
                        payload = {"q": prompt, "thread_id": st.session_state.session_id}
                        response = requests.post(url, json=payload, headers=_api_headers(), timeout=60)
                        data = response.json()
                    
                    # Show Reasoning Steps from Backend
                    steps = data.get("thought_process", [])
                    for step in steps:
                        st.write(f"⚙️ {step}")
                    
                    status.update(label="✅ Answer Synthesized", state="complete", expanded=False)
                    
                    # --- SHOW SOURCES (NESTED EXPANDABLES) ---
                    sources = data.get("sources", [])
                    if sources:
                        with st.expander("📄 View Retrieved Context (Sources)"):
                            for i, source in enumerate(sources):
                                # Create a preview title for each chunk
                                preview = source[:100].replace("\n", " ") + "..."
                                with st.expander(f"Chunk {i+1}: {preview}"):
                                    st.info(source)
                except Exception as e:
                    logfire.error(f"❌ UI-Backend Connection Failed: {e}")
                    status.update(label="❌ Connection Failed", state="error")
                    st.error(f"Backend error ({base_url}/query): {type(e).__name__}: {e}")
                    st.stop()

            # Final Answer Streaming
            answer_placeholder = st.empty()
            full_answer = data.get("answer", "No response.")
            
            curr_text = ""
            for char in full_answer:
                curr_text += char
                answer_placeholder.markdown(curr_text + "▌")
                time.sleep(0.005)
            
            answer_placeholder.markdown(full_answer)
            st.session_state.messages.append({"role": "assistant", "content": full_answer})
            logfire.info("✅ Chat cycle completed successfully.")
