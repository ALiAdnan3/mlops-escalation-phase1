"""Service configuration from environment variables (or a local .env). Every field has a safe default,
so `make serve` works on a laptop with only models/champion present."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    # Model source: MODEL_URI (registry alias, needs MLFLOW_TRACKING_URI) wins; MODEL_DIR is the baked-in
    # fallback, so the container still starts if the registry is down.
    model_dir: str = "models/champion"
    model_uri: str | None = None            # e.g. models:/escalation-model@champion
    reload_interval_s: int = 30             # how often to check whether the alias moved
    admin_token: str | None = None          # enables POST /admin/reload; unset = endpoint disabled

    # Optional LLM answer writer (any OpenAI-compatible endpoint; Ollama by default)
    llm_enabled: bool = False
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2:3b"
    llm_api_key: str = "ollama"             # Ollama ignores it; hosted providers need a real key
    llm_timeout_s: float = 20.0

    log_level: str = "INFO"
    log_raw_queries: bool = False           # support queries contain PII; off unless debugging
    prediction_log_path: str = "logs/predictions.jsonl"
    max_query_chars: int = 500              # same bound as the validation gate


@lru_cache
def get_settings() -> Settings:
    return Settings()
