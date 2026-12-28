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

    # --- LLM gateway (LiteLLM proxy) ---
    # The app speaks the OpenAI protocol to the proxy. Provider keys (Anthropic,
    # Gemini) live in the proxy's environment, not here.
    # Optional so each entrypoint (ingestion, query, eval) only needs its own keys.
    litellm_base_url: str = "http://localhost:4000/v1"
    litellm_api_key: SecretStr | None = None  # the app's virtual key, not a provider key
    litellm_chat_model: str = "novo-chat"  # model alias defined in deploy/litellm/config.yaml
    llm_max_tokens: int = Field(default=2000, ge=1)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    judge_groq: SecretStr | None = None  # eval judge only

    # --- Chat history (Postgres) ---
    # Stores conversation state per thread_id so a page refresh or API restart
    # keeps the history. Empty = in-memory only (lost on restart).
    chat_database_url: SecretStr | None = None

    # --- Semantic cache (Redis Stack) ---
    # Similar first-turn questions get the cached answer; the LLM is not called.
    # Empty redis_url = cache off.
    redis_url: str = ""
    semantic_cache_enabled: bool = True
    # Cosine similarity (1.0 = same meaning) needed for a hit. Tune on real questions.
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    semantic_cache_ttl_s: int = Field(default=86400, ge=1)

    # --- Gemini (embeddings only) ---
    gemini_api_key: SecretStr | None = None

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

    # --- Observability (optional) ---
    logfire_token: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "novo-rag"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_tracing: bool = True  # tracing still needs an API key to send anything


@lru_cache
def get_settings() -> Settings:
    return Settings()
