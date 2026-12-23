from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import get_settings


@lru_cache
def get_chat_model() -> ChatOpenAI:
    """
    SubQ chat model used by the planner and the responder. Connects directly for now;
    a gateway can be added later by changing only this function.
    """
    settings = get_settings()
    if settings.subq_api_key is None:
        raise RuntimeError("SUBQ_API_KEY is not set; it is required to call the LLM.")
    return ChatOpenAI(
        model=settings.subq_model,
        api_key=settings.subq_api_key,
        base_url=settings.subq_base_url,
        max_tokens=settings.llm_max_tokens,
    )
