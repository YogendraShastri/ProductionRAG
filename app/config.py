from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / `.env`.

    Fields without a default are required: the app fails at startup with a
    clear validation error if they are missing.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env holds vars (e.g. BACKEND_URL) not modelled here
        case_sensitive=False,
    )

    # --- LLMs ---
    # Optional so each entrypoint (ingestion, query, eval) only needs its own keys.
    gemini_api_key: SecretStr | None = None
    subq_api_key: SecretStr | None = None
    subq_model: str = "subq-savant-1.4"
    subq_base_url: str = "https://api.subq.ai/v1"
    judge_groq: SecretStr | None = None  # eval judge only

    # --- Qdrant ---
    qdrant_url: str = Field(validation_alias="QDRANT_CLUSTER_ENDPOINT")
    qdrant_api_key: SecretStr
    qdrant_collection: str = "enterprise_rag"

    # --- Gateway / observability (optional) ---
    portkey_api_key: SecretStr | None = None
    logfire_token: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
