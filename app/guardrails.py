"""
NeMo Guardrails wrapper: input and output checks, plus the knowledge-base grounding check.

Rails are configured in `guardrails/` (config.yml, prompts.yml, rails.co, actions.py).
The guardrail LLM is the same gateway model as the answers (get_chat_model()), so
guardrail calls share the LiteLLM retries, fallbacks and tracing.

Failure policy: if a guardrail call errors (gateway down, timeout), the exception
propagates and the request fails. We do not let unchecked content through.
"""

import asyncio
import re
import threading
from functools import lru_cache
from pathlib import Path

import logfire
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from app.llm import get_chat_model

CONFIG_DIR = Path(__file__).resolve().parent.parent / "guardrails"

# What the user sees when a rail blocks. The first is NeMo's built-in refusal, used by
# the self-check flows. The second comes from rails.co for personal data.
REFUSAL = "I'm sorry, I can't respond to that."
PII_REFUSAL = (
    "Please don't share personal or account details in this chat. "
    "Ask a general question about our products instead."
)
NOT_IN_KB = "I couldn't find that in the Novo knowledge base, so I can't answer it reliably."


def _last_verdict(text: str) -> bool | None:
    """
    The judge's verdict is the LAST yes/no word in its reply. Reasoning text often
    contains "yes" or "no" before the verdict, so the first match is not reliable.
    Returns None when the reply has no clear verdict.
    """
    words = re.findall(r"\b(yes|no)\b", str(text).lower())
    if not words:
        return None
    return words[-1] == "yes"


def yes_no_verdict(response: str) -> tuple[bool]:
    """
    NeMo output parser for the self-check tasks. Returns (is_safe,) where is_safe is
    True only for a clear "no" (not blocked). An unclear reply counts as blocked.
    """
    verdict = _last_verdict(response)
    return (verdict is False,)


@lru_cache
def get_rails() -> LLMRails:
    config = RailsConfig.from_path(str(CONFIG_DIR))
    rails = LLMRails(config, llm=get_chat_model())
    rails.register_output_parser(yes_no_verdict, "yes_no_verdict")
    return rails


# NeMo's LLM client is bound to the event loop it first runs on. Calling asyncio.run()
# per request closes that loop, and the next call fails with "Event loop is closed".
# So all rail calls go to one long-lived loop running in a background thread.
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _run(coro):
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="guardrails-loop").start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


async def _check_input(text: str) -> tuple[bool, str]:
    result = await get_rails().check_async(
        [{"role": "user", "content": text}], rail_types=[RailType.INPUT]
    )
    if result.status == RailStatus.BLOCKED:
        message = PII_REFUSAL if result.rail and "personal data" in result.rail else REFUSAL
        logfire.warn("input blocked by guardrails", rail=result.rail)
        return False, message
    return True, text


async def _check_output(user_text: str, answer: str) -> tuple[bool, str]:
    messages = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer},
    ]
    result = await get_rails().check_async(messages, rail_types=[RailType.OUTPUT])
    if result.status == RailStatus.BLOCKED:
        logfire.warn("output blocked by guardrails", rail=result.rail)
        return False, REFUSAL
    if result.status == RailStatus.MODIFIED:
        return True, result.content  # PII masked by the output rails
    return True, answer


def check_input(text: str) -> tuple[bool, str]:
    """Returns (allowed, text_to_show). Runs the input rails on the user's message."""
    return _run(_check_input(text))


def check_output(user_text: str, answer: str) -> tuple[bool, str]:
    """Returns (allowed, text_to_show). Runs the output rails on the answer."""
    return _run(_check_output(user_text, answer))


def is_grounded(answer: str, documents: list[str]) -> bool:
    """
    Knowledge-base rail: does the answer rely only on the retrieved chunks?
    A yes/no judge through the same gateway model. Used only for technical answers.
    """
    context = "\n\n".join(documents)
    prompt = (
        "You check whether an ANSWER is supported by the CONTEXT.\n"
        "Reply with exactly one word: yes if every factual claim in the ANSWER is supported "
        "by the CONTEXT, or no otherwise.\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nSupported (yes or no):"
    )
    verdict = _last_verdict(get_chat_model().invoke(prompt).content)
    # Here "yes" means supported. A missing or unclear verdict counts as not grounded.
    return verdict is True
