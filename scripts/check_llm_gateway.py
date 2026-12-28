"""
Smoke test for the LLM gateway. Run from the project root:

    PYTHONPATH=. python scripts/check_llm_gateway.py

It sends one tiny prompt through the same get_chat_model() the planner and responder
use, so it proves the app -> LiteLLM -> provider path end to end.
"""

import sys
import time

from app.config import get_settings
from app.llm import get_chat_model
from app.observability import setup_observability


def main() -> int:
    setup_observability(service_name="novo-rag-smoke-test")  # enables LangSmith tracing if configured
    settings = get_settings()
    print(f"gateway: {settings.litellm_base_url}  model alias: {settings.litellm_chat_model}")
    start = time.perf_counter()
    try:
        reply = get_chat_model().invoke("Reply with exactly: pong").content
    except Exception as exc:  # report, don't hide, whatever went wrong
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return 1
    elapsed = time.perf_counter() - start
    print(f"OK in {elapsed:.2f}s, reply: {str(reply).strip()!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
