import os

import logfire

from app.config import get_settings

_configured = False


def _configure_langsmith() -> None:
    """
    LangChain reads LangSmith settings from os.environ, but pydantic-settings only
    reads `.env` into Settings. Export them here so tracing does not depend on
    whether load_dotenv() ran first. Without an API key, nothing is exported
    and LangChain stays untraced.
    """
    settings = get_settings()
    if settings.langsmith_api_key is None or not settings.langsmith_tracing:
        return
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint


def setup_observability(service_name: str = "production-rag") -> None:
    """
    Configure logfire once per process. Call it from entrypoints (CLI, API),
    never from library modules.

    The token comes from Settings because pydantic-settings reads `.env` without
    exporting it to os.environ, so logfire would not see LOGFIRE_TOKEN itself.
    With no token, spans still print to the console and nothing is sent.
    """
    global _configured
    if _configured:
        return
    _configure_langsmith()
    token = get_settings().logfire_token
    logfire.configure(
        service_name=service_name,
        token=token.get_secret_value() if token else None,
        send_to_logfire="if-token-present",
    )
    _configured = True
