"""Answer writer for queries the escalation model lets through.

The ML model decides *whether* the bot answers; the LLM only rephrases the retrieved KB answers into a
reply. If the LLM is disabled, slow or down, the top KB answer is returned verbatim ("extractive"), so
the system never blocks on it. Works with Ollama or any OpenAI-compatible /chat/completions endpoint.

LangSmith: `traceable` only sends traces when LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set;
otherwise it is a no-op, so no key is needed to run anything.
"""
from __future__ import annotations

import logging
import time

import httpx
from langsmith import traceable

from src.service.settings import Settings
from src.service.telemetry import LLM_LATENCY, LLM_REQUESTS

log = logging.getLogger("llm")

PROMPT_VERSION = "answer-v1"       # logged with every reply; bump when the prompt changes
SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer the customer using ONLY the reference answers below. "
    "Be concise (under 120 words) and friendly. Keep placeholders like {{Order Number}} exactly as written. "
    "If the references don't answer the question, say you'll connect them with a human agent."
)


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
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={"model": settings.llm_model, "messages": build_messages(query, references),
                      "temperature": 0.2, "max_tokens": 300})
            resp.raise_for_status()
            answer = resp.json()["choices"][0]["message"]["content"].strip()
        LLM_REQUESTS.labels("ok").inc()
        return answer, "llm"
    except httpx.TimeoutException:
        LLM_REQUESTS.labels("timeout").inc()
        log.warning("llm timeout after %.1fs, using extractive answer", settings.llm_timeout_s)
    except Exception as e:                 # connection refused, bad status, malformed JSON...
        LLM_REQUESTS.labels("error").inc()
        log.warning("llm error (%s), using extractive answer", type(e).__name__)
    finally:
        LLM_LATENCY.observe(time.perf_counter() - start)
    return references[0], "extractive"
