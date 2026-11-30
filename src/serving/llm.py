"""Answer writer for queries the escalation model lets through.

The ML model decides *whether* the bot answers; the LLM only rephrases the retrieved KB answers into a
reply. If the LLM is disabled, slow or down, the top KB answer is returned verbatim ("extractive"), so
the system never blocks on it. Works with Ollama or any OpenAI-compatible /chat/completions endpoint.

Resilience: transient failures (timeout, 429, 5xx) are retried with exponential backoff + jitter, and a
circuit breaker stops calling an LLM that keeps failing, so chat stays fast while it is down.

LangSmith: `traceable` only sends traces when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set;
otherwise it is a no-op, so no key is needed to run anything.
"""
from __future__ import annotations

import logging
import time

import httpx
from langsmith import traceable
from prometheus_client import Gauge

from src.common.resilience import CircuitBreaker, retrying
from src.serving.settings import Settings, get_settings
from src.serving.telemetry import LLM_LATENCY, LLM_REQUESTS

log = logging.getLogger("llm")

PROMPT_VERSION = "answer-v1"       # logged with every reply; bump when the prompt changes
SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer the customer using ONLY the reference answers below. "
    "Be concise (under 120 words) and friendly. Keep placeholders like {{Order Number}} exactly as written. "
    "If the references don't answer the question, say you'll connect them with a human agent."
)


CIRCUIT_STATE = Gauge("support_llm_circuit_state", "LLM circuit breaker: 0 closed, 1 half-open, 2 open")
_STATE_VALUE = {CircuitBreaker.CLOSED: 0, CircuitBreaker.HALF_OPEN: 1, CircuitBreaker.OPEN: 2}
_s = get_settings()
breaker = CircuitBreaker("llm", _s.llm_breaker_failures, _s.llm_breaker_reset_s,
                         on_change=lambda state: CIRCUIT_STATE.set(_STATE_VALUE[state]))


def build_messages(query: str, references: list[str]) -> list[dict]:
    refs = "\n\n".join(f"[{i + 1}] {r}" for i, r in enumerate(references))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Reference answers:\n{refs}\n\nCustomer: {query}"}]


def _redact(inputs: dict) -> dict:
    """What LangSmith records: sizes only. `settings` holds secrets and the query may hold PII."""
    return {"query_chars": len(inputs.get("query") or ""), "n_references": len(inputs.get("references") or [])}


@traceable(name="answer_generation", run_type="llm", process_inputs=_redact)
async def write_answer(settings: Settings, query: str, references: list[str]) -> tuple[str, str]:
    """Returns (answer, source) where source is "llm" or "extractive"."""
    if not settings.llm_enabled or not references:
        return (references[0] if references else ""), "extractive"
    if not breaker.allow():                 # LLM known to be down: don't wait for another timeout
        LLM_REQUESTS.labels("circuit_open").inc()
        return references[0], "extractive"
    start = time.perf_counter()
    try:
        answer = await _complete(settings, build_messages(query, references))
        breaker.record_success()
        LLM_REQUESTS.labels("ok").inc()
        return answer, "llm"
    except httpx.TimeoutException:
        breaker.record_failure()
        LLM_REQUESTS.labels("timeout").inc()
        log.warning("llm timeout after %.1fs, using extractive answer", settings.llm_timeout_s)
    except Exception as e:                 # connection refused, bad status, malformed JSON...
        breaker.record_failure()
        LLM_REQUESTS.labels("error").inc()
        log.warning("llm error (%s), using extractive answer", type(e).__name__)
    except BaseException:                  # cancelled (client gone, shutdown): still settle the breaker,
        breaker.record_failure()           # or a half-open trial slot would never be released
        raise
    finally:
        LLM_LATENCY.observe(time.perf_counter() - start)
    return references[0], "extractive"


async def _complete(settings: Settings, messages: list[dict]) -> str:
    # short backoff (cap 2 s): a user is waiting on this reply
    @retrying(attempts=settings.llm_retries, base=0.25, cap=2.0)
    async def call() -> str:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={"model": settings.llm_model, "messages": messages, "temperature": 0.2, "max_tokens": 300})
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    return await call()
