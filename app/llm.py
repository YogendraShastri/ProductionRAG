from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import get_settings


@lru_cache
def get_chat_model() -> BaseChatModel:
    """
    Chat model used by the planner and the responder: SubQ first, with Gemini as a
    backup. If the SubQ call raises (network error, rate limit, 5xx, bad response),
    the same prompt is retried on Gemini. If GEMINI_API_KEY is not set, there is no
    backup and SubQ errors propagate as before.
    """
    settings = get_settings()
    if settings.subq_api_key is None:
        raise RuntimeError("SUBQ_API_KEY is not set; it is required to call the LLM.")

    primary = ChatOpenAI(
        model=settings.subq_model,
        api_key=settings.subq_api_key,
        base_url=settings.subq_base_url,
        max_tokens=settings.llm_max_tokens,
    )
    if settings.gemini_api_key is None:
        return primary

    backup = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.gemini_api_key.get_secret_value(),
        max_output_tokens=settings.llm_max_tokens,
    )
    return primary.with_fallbacks([backup], exceptions_to_handle=(Exception,))
