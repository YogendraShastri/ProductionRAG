from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import get_settings


@lru_cache
def get_chat_model() -> BaseChatModel:
    """
    Chat model for the planner and the responder.

    All provider routing, retries and fallbacks happen in the LiteLLM proxy
    (deploy/litellm/config.yaml). The app only speaks the OpenAI protocol to it,
    using a model alias, so swapping or adding providers needs no code change here.
    """
    settings = get_settings()
    if settings.litellm_api_key is None:
        raise RuntimeError("LITELLM_API_KEY is not set; it is required to call the LLM gateway.")

    return ChatOpenAI(
        model=settings.litellm_chat_model,
        api_key=settings.litellm_api_key.get_secret_value(),
        base_url=settings.litellm_base_url,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_s,
        # The proxy retries. Client-side retries would multiply with them.
        max_retries=0,
    )
