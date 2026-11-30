"""LLM client for the support agent: OpenAI-compatible /chat/completions with tool calling.

The ML model decides *whether* the bot answers; the LLM (via the agent in src/agent/) writes the reply
and may call tools. Works with OpenAI (default when OPENAI_API_KEY is set), Ollama or any
OpenAI-compatible endpoint. If the LLM is disabled, failing or its circuit is open, `complete` raises
LLMUnavailable and the agent answers extractively (the best KB answer), so chat never blocks on it.

Resilience: transient failures (timeout, 429, 5xx) are retried with exponential backoff + jitter, and a
circuit breaker stops calling an LLM that keeps failing.

LangSmith: `traceable` only sends traces when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set, and
`_redact` keeps secrets and the customer's text out of them (sizes only).
"""
from __future__ import annotations

import logging
import time

import httpx
from langsmith import traceable
from prometheus_client import Counter, Gauge

from src.common.resilience import CircuitBreaker, retrying
from src.serving.settings import Settings, get_settings
from src.serving.telemetry import LLM_LATENCY, LLM_REQUESTS

log = logging.getLogger("llm")

PROMPT_VERSION = "agent-v1"        # logged with every reply; bump when the system prompt or tools change
LLM_TOKENS = Counter("support_llm_tokens_total", "LLM tokens used", ["kind"])     # cost tracking
CIRCUIT_STATE = Gauge("support_llm_circuit_state", "LLM circuit breaker: 0 closed, 1 half-open, 2 open")
_STATE_VALUE = {CircuitBreaker.CLOSED: 0, CircuitBreaker.HALF_OPEN: 1, CircuitBreaker.OPEN: 2}
_s = get_settings()
breaker = CircuitBreaker("llm", _s.llm_breaker_failures, _s.llm_breaker_reset_s,
                         on_change=lambda state: CIRCUIT_STATE.set(_STATE_VALUE[state]))


class LLMUnavailable(RuntimeError):
    """Disabled, circuit open, or the call failed after retries: answer without the LLM."""


def _redact(inputs: dict) -> dict:
    """What LangSmith records: sizes only. `settings` holds secrets and messages may hold PII."""
    return {"n_messages": len(inputs.get("messages") or []), "n_tools": len(inputs.get("tools") or [])}


def request_body(settings: Settings, messages: list[dict], tools: list[dict] | None) -> dict:
    body: dict = {"model": settings.llm_model, "messages": messages}
    if tools:
        body |= {"tools": tools, "tool_choice": "auto"}
    if settings.is_openai:
        # OpenAI's reasoning models take max_completion_tokens and reject a custom temperature
        body["max_completion_tokens"] = settings.llm_max_tokens
        if settings.llm_reasoning_effort:
            body["reasoning_effort"] = settings.llm_reasoning_effort
    else:
        body |= {"max_tokens": settings.llm_max_tokens, "temperature": 0.2}
    return body


@traceable(name="llm_completion", run_type="llm", process_inputs=_redact)
async def complete(settings: Settings, messages: list[dict], tools: list[dict] | None = None) -> dict:
    """One chat completion. Returns the assistant message (may contain `tool_calls`)."""
    if not settings.llm_enabled:
        raise LLMUnavailable("LLM disabled")
    if not breaker.allow():                 # LLM known to be down: don't wait for another timeout
        LLM_REQUESTS.labels("circuit_open").inc()
        raise LLMUnavailable("circuit open")
    start = time.perf_counter()
    try:
        message = await _post(settings, request_body(settings, messages, tools))
        breaker.record_success()
        LLM_REQUESTS.labels("ok").inc()
        return message
    except httpx.TimeoutException as e:
        breaker.record_failure()
        LLM_REQUESTS.labels("timeout").inc()
        log.warning("llm timeout after %.1fs", settings.llm_timeout_s)
        raise LLMUnavailable("timeout") from e
    except Exception as e:                 # connection refused, bad status, malformed JSON...
        breaker.record_failure()
        LLM_REQUESTS.labels("error").inc()
        log.warning("llm error (%s)", type(e).__name__)
        raise LLMUnavailable(type(e).__name__) from e
    except BaseException:                  # cancelled (client gone, shutdown): still settle the breaker,
        breaker.record_failure()           # or a half-open trial slot would never be released
        raise
    finally:
        LLM_LATENCY.observe(time.perf_counter() - start)


async def _post(settings: Settings, body: dict) -> dict:
    # short backoff (cap 2 s): a user is waiting on this reply
    @retrying(attempts=settings.llm_retries, base=0.25, cap=2.0)
    async def call() -> dict:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            resp = await client.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                                     headers={"Authorization": f"Bearer {settings.llm_key}"}, json=body)
            resp.raise_for_status()
            data = resp.json()
        usage = data.get("usage") or {}
        LLM_TOKENS.labels("prompt").inc(usage.get("prompt_tokens", 0))
        LLM_TOKENS.labels("completion").inc(usage.get("completion_tokens", 0))
        return data["choices"][0]["message"]
    return await call()
