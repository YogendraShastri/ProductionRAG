import logfire

from app.config import get_settings

_configured = False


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
    token = get_settings().logfire_token
    logfire.configure(
        service_name=service_name,
        token=token.get_secret_value() if token else None,
        send_to_logfire="if-token-present",
    )
    _configured = True
