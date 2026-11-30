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

    # LLM for the support agent (any OpenAI-compatible endpoint: OpenAI, Ollama, ...)
    llm_enabled: bool = False
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2:3b"
    llm_api_key: str = "ollama"             # Ollama ignores it; hosted providers need a real key
    openai_api_key: str | None = None       # used instead of LLM_API_KEY when calling api.openai.com
    llm_timeout_s: float = 20.0
    llm_max_tokens: int = 600               # reply budget (reasoning models spend some of it thinking)
    llm_reasoning_effort: str = ""          # e.g. "minimal" for OpenAI reasoning models; empty = not sent
    agent_max_tool_rounds: int = 3          # LLM <-> tools round trips before answering anyway
    tickets_path: str = "logs/tickets.jsonl"    # mock helpdesk used by the create_ticket tool

    llm_retries: int = 2                    # attempts per call, transient errors only (timeout, 429, 5xx)
    llm_breaker_failures: int = 3           # consecutive failures that open the circuit
    llm_breaker_reset_s: float = 30.0       # how long it stays open before one trial call

    # Shadow deployment: also score every request with this alias, off the response path, and compare
    shadow_model_uri: str | None = None     # e.g. models:/escalation-model@challenger
    shadow_sample_rate: float = 0.25        # share of requests also scored by the shadow (it doubles CPU)

    # Protection (see protection.py)
    rate_limit_enabled: bool = True
    rate_limit: str = "60/minute"           # per client on each /v1 route; "limits" syntax, e.g. "10/second"
    rate_limit_storage_uri: str = "memory://"   # redis://redis:6379 to share limits across replicas
    api_keys: str = ""                      # comma-separated; empty = open (demo). Clients send X-API-Key
    max_inflight: int = 32                  # concurrent /v1 requests before shedding load with 503
    max_body_bytes: int = 16_384
    cors_origins: str = ""                  # comma-separated origins allowed to call the API from a browser

    log_level: str = "INFO"
    log_raw_queries: bool = False           # support queries contain PII; off unless debugging
    prediction_log_path: str = "logs/predictions.jsonl"
    max_query_chars: int = 500              # same bound as the validation gate

    @property
    def is_openai(self) -> bool:
        return "api.openai.com" in self.llm_base_url

    @property
    def llm_key(self) -> str:
        return self.openai_api_key if self.is_openai and self.openai_api_key else self.llm_api_key

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
