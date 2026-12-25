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
    llm_max_tokens: int = Field(default=2000, ge=1)
    # Backup chat model, used when the primary SubQ call fails. Needs GEMINI_API_KEY.
    gemini_chat_model: str = "gemini-2.5-flash"
    judge_groq: SecretStr | None = None  # eval judge only

    # --- Embeddings ---
    # Changing the model or dimension means re-embedding everything: the vector
    # spaces are incompatible, and the Qdrant collection size is fixed.
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = Field(default=3072, ge=128, le=3072)  # MRL: 128-3072
    embedding_batch_size: int = Field(default=32, ge=1)
 
    # --- Qdrant ---
    qdrant_url: str = Field(validation_alias="QDRANT_CLUSTER_ENDPOINT")
    qdrant_api_key: SecretStr
    qdrant_collection: str = "novo_rag_db"

    # --- Gateway / observability (optional) ---
    portkey_api_key: SecretStr | None = None
    logfire_token: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
