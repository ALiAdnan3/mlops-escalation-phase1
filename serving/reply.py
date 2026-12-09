"""Reply builder: grounded template (always) + optional OpenAI polish. Owner: B.

    build_reply(prediction, fields, tool, redis, llm=None)
        -> {"reply": str, "reply_path": "template"|"llm", "fallback_reason": str|None}   (never raises)

1. Template path, always computed and always the fallback:
     escalated -> a hand-off message chosen by intent (the app creates the ticket and returns its id);
     otherwise -> one sentence from the tool result (if a tool ran) + the best retrieved KB answer with
                  every {{placeholder}} filled from the UI fields or neutral wording.
2. LLM path, only when enabled: LLM_PROVIDER=openai, OPENAI_API_KEY and LLM_MODEL set (or an `llm`
   callable passed in). The LLM rewrites the template using only the retrieved material. Any timeout,
   error, empty answer, leftover placeholder or cap hit falls back to the template, with the reason in
   `fallback_reason` (contract values: llm_disabled, timeout, error, empty, placeholder_leak, daily_cap,
   rate_cap). LLM_REASONING_EFFORT (none|low|...) is passed to reasoning models only when set.

Cost guard (Redis): llm_calls:<YYYY-MM-DD> counts calls per day (cap LLM_DAILY_CAP, default 300,
TTL 2 days); llm_rl:<ip>:<YYYYMMDDHHMM> counts calls per client IP per minute (cap LLM_PER_IP_PER_MIN,
default 5, TTL 120 s), only when the app has set CLIENT_IP. No Redis -> no LLM (caps can't be enforced).

Metrics (hash `metrics`, rendered by telemetry): llm:ok | llm:fallback:<reason>, and tool:<name>
when a tool ran.

Tracing (optional): with LANGSMITH_TRACING=true and LANGSMITH_API_KEY set, every OpenAI call is sent to
LangSmith (project LANGSMITH_PROJECT): prompt, retrieved material, reply, latency, tokens, tagged with the
intent, escalate decision, model version and tool. Off otherwise. Traces are flushed for at most
LANGSMITH_FLUSH_S seconds (default 0.5) after the call, so a serverless instance that freezes after the
response does not lose them; tracing can never change or break a reply.
"""
from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("serving.reply")

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "reply_v1.txt"
PLACEHOLDER_RE = re.compile(r"\{\{|\}\}")              # any leftover brace pair counts as a leak
MAX_KB_CHARS = 900
CLIENT_IP: contextvars.ContextVar[str | None] = contextvars.ContextVar("client_ip", default=None)
TRACE_META: contextvars.ContextVar[dict | None] = contextvars.ContextVar("trace_meta", default=None)
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# ============================================================================ placeholders
# Placeholders that stand for a VALUE get neutral wording; all others are UI labels such as
# '{{Order Status}}' and keep their label without braces. Matching is case-insensitive.
_ID_FIELDS = {"order number": "order_number"}             # placeholder -> UI field that can fill it
_IDENTIFIERS = ("order number", "invoice number", "tracking number")
_NAME_RE = r"(?:salutation|client (?:first |last |full )?name|person name|full name|invoice name|client name)"
_VALUE_WORDS = [                                          # (regex on the inner name, replacement)
    (r"account type", "Premium"),
    (r"account category|profile type", "Business"),
    (r"online company portal info", "account portal"),
    (r"online order interaction", "Order History"),
    (r".*(?:hours|opening time|closing time|start time|end time|support days)", "business hours"),
    (r".*(?:phone|hotline|toll-free|contact number).*", "our support line"),
    (r".*(?:url|website).*", "our website"),
    (r".*email.*", "our support email address"),
    (r"date range", "a few"),
    (r"(?:delivery )?date|eta|delivery time|estimated delivery time", "the scheduled date"),
    (r"delivery city|city \d|destination", "your city"),
    (r"delivery country|country", "your country"),
    (r"store location|store address", "one of our stores"),
    (r"(?:refund|money) amount", "the amount"),
    (r"currency symbol", ""),
    (r"company name|company|companyname|business name anonymized", "our company"),
]
_VALUE_WORDS = [(re.compile(rf"^(?:{p})$", re.I), w) for p, w in _VALUE_WORDS]


def _sub_ci(pattern: str, repl, text: str) -> str:
    return re.sub(pattern, repl, text, flags=re.I)


def fill_placeholders(text: str, fields: dict | None = None) -> str:
    """Replace every {{...}} in a KB answer. The result never contains '{{' or '}}'."""
    fields = {k: str(v).strip() for k, v in (fields or {}).items() if v is not None and str(v).strip()}
    t = text or ""
    # 1. collapse repeats: "{{Order Number}} {{Order Number}}" -> one
    t = re.sub(r"(\{\{[^{}]+\}\})(?:\s*\1)+", r"\1", t)
    # 2. multi-placeholder phrases
    t = _sub_ci(rf"(?:\{{\{{{_NAME_RE}\}}\}}[\s,]*)+", "the account holder ", t)
    t = _sub_ci(r"\$?\{\{currency symbol\}\}\s*\{\{(?:refund|money) amount\}\}|\$\{\{(?:refund|money) amount\}\}",
                "the amount", t)
    t = _sub_ci(r"our website (?:at|via) \{\{[^{}]*(?:url|website)[^{}]*\}\}", "our website", t)
    t = _sub_ci(r"\b(?:our|the) \{\{[^{}]*(?:url|website)[^{}]*\}\}", "our website", t)
    t = _sub_ci(r"\ba \{\{date range\}\}", "a date range", t)
    # 3. identifiers: the UI field if given, else "your order" style wording
    for label in _IDENTIFIERS:
        field = _ID_FIELDS.get(label)
        value = fields.get(field) if field else None
        noun = label.split()[0]                                  # order / invoice / tracking
        ph = rf"\{{\{{{label}\}}\}}"
        if value:
            t = _sub_ci(ph, lambda m, v=value: v, t)
        else:
            t = _sub_ci(rf"\b(?:the |your )?{noun}(?: number)?\s*(?:#|no\.?)?\s*{ph}", f"your {noun}", t)
            t = _sub_ci(rf"\b(?:the |your )?(bill|invoice|order|purchase|refund|shipment|package)\s*#\s*{ph}",
                        lambda m: f"your {m.group(1).lower()}", t)
            t = _sub_ci(rf"#\s*{ph}", label, t)
    # 4. single placeholders, innermost first (handles nesting like {{Upgrade to {{Account Type}}}})
    def one(m: re.Match) -> str:
        inner = m.group(1).strip().replace("_", " ")
        for rx, word in _VALUE_WORDS:
            if rx.match(inner):
                return word
        if inner.lower() in _IDENTIFIERS:
            return inner.lower()
        return inner                                             # UI label: keep it, drop the braces
    for _ in range(5):
        new = re.sub(r"\{\{([^{}]*)\}\}", one, t)
        if new == t:
            break
        t = new
    # 5. safety net and tidy-up
    t = t.replace("{{", "").replace("}}", "")
    t = re.sub(r"(['\"])([^'\"\n]+)\1 or \1\2\1", r"\1\2\1", t)    # "'Order History' or 'Order History'"
    t = re.sub(r"\b(the|a|our|your) \1\b", r"\1", t, flags=re.I)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" +([,.;:!?])", r"\1", t)
    return t.strip()


def _trim(text: str, limit: int = MAX_KB_CHARS) -> str:
    """Cut long KB answers at the last sentence end before `limit`."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("\n"))
    return (cut[:end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + " ...").strip()


# ============================================================================ template path
HANDOFF = {
    "complaint": "I'm sorry about your experience. I've passed this to a member of our support team, "
                 "who will follow up with you personally.",
    "contact_human_agent": "Of course. I'm connecting you with a member of our support team, who will get "
                           "back to you shortly.",
    "payment_issue": "Because this involves a payment, I've handed it to a billing specialist who will "
                     "contact you shortly.",
    "delete_account": "Because closing an account can't be undone, a member of our team will confirm the "
                      "request with you before anything happens.",
}
HANDOFF_DEFAULT = ("I've passed your message to a member of our support team, who will get back to you "
                   "shortly.")
HANDOFF_SUFFIX = " Your ticket number is shown with this reply."
GENERIC = "Thanks for reaching out. Could you tell me a little more about what you need help with?"
CLOSING = "Is there anything else I can help you with?"
TOOL_UNRESOLVED = {"need_order_number", "invalid_order_number", "not_found", "unavailable"}


def tool_sentence(tool: dict | None) -> str:
    """One plain sentence from a tool result (serving/tools.py statuses)."""
    if not tool:
        return ""
    r, n = tool.get("result") or {}, (tool.get("args") or {}).get("order_number")
    s = r.get("status")
    if s == "need_order_number":
        return "If you share your order number, I can look this up for you."
    if s == "invalid_order_number":
        return "That order number doesn't look right. Please check it and try again."
    if s == "not_found":
        return f"I couldn't find an order with the number {n}. Please check it and try again."
    if s == "unavailable":
        return "I can't reach the order system right now, so here is some general guidance."
    name = tool.get("name")
    if name == "get_order_status":
        return {
            "processing": f"Order {n} is being processed and should arrive by {r.get('eta')}.",
            "shipped": f"Order {n} has shipped with {r.get('carrier')} and is expected by {r.get('eta')}.",
            "delivered": f"Order {n} has been delivered.",
            "cancelled": f"Order {n} was cancelled.",
        }.get(s, f"Order {n} has the status: {s}.")
    if name == "cancel_order":
        if s == "cancellation_confirmed":
            return f"Order {n} was still being processed, so it can be cancelled. I've confirmed the cancellation."
        return f"Order {n} can't be cancelled because it is {r.get('reason', s)}."
    if name == "get_refund_status":
        amount = f"{r['amount']:.2f} {r.get('currency', '')}".strip() if "amount" in r else "the refund"
        return {
            "no_refund": f"There is no refund request on order {n}.",
            "requested": f"Your refund of {amount} for order {n} was requested on {r.get('requested')} and is being reviewed.",
            "approved": f"Your refund of {amount} for order {n} has been approved and will be paid out soon.",
            "paid": f"Your refund of {amount} for order {n} has been paid.",
            "rejected": f"Your refund for order {n} was not approved: {r.get('reason', 'see our refund policy')}.",
        }.get(s, f"Your refund for order {n} has the status: {s}.")
    return ""


def template_reply(prediction: dict, fields: dict | None, tool: dict | None) -> str:
    if prediction.get("escalate"):
        return HANDOFF.get(prediction.get("intent"), HANDOFF_DEFAULT) + HANDOFF_SUFFIX
    parts = [tool_sentence(tool)]
    if parts[0] and (tool.get("result") or {}).get("status") not in TOOL_UNRESOLVED:
        return f"{parts[0]} {CLOSING}"          # the tool answered: the generic KB how-to would contradict it
    matches = prediction.get("matches") or []
    if matches and matches[0].get("text"):
        parts.append(_trim(fill_placeholders(matches[0]["text"], fields)))
    text = " ".join(p for p in parts if p).strip()
    return text or GENERIC


# ============================================================================ LLM path
class OpenAIResponder:
    """Calls the OpenAI Responses API. `client` can be injected (tests); otherwise built lazily."""

    def __init__(self, model: str, api_key: str | None = None, timeout: float = 4.0,
                 max_output_tokens: int = 300, client=None, reasoning_effort: str | None = None):
        self.model, self.max_output_tokens = model, max_output_tokens
        # Reasoning models spend output tokens on hidden reasoning first; with a 300-token cap that can leave
        # nothing for the answer (empty -> template fallback). Sent only when set: other models reject it.
        self.reasoning_effort = reasoning_effort or None
        self.tracer = None                                 # langsmith Client when tracing is on
        if client is None:
            from openai import OpenAI                      # imported only when the LLM is enabled
            client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
            client, self.tracer = _maybe_trace(client, model, self.reasoning_effort)
        self.client = client

    def __call__(self, system: str, user: str) -> str:
        extra = {"reasoning": {"effort": self.reasoning_effort}} if self.reasoning_effort else {}
        if self.tracer is not None:
            extra["langsmith_extra"] = {"metadata": dict(TRACE_META.get() or {})}
        resp = self.client.responses.create(model=self.model, instructions=system, input=user,
                                            max_output_tokens=self.max_output_tokens, **extra)
        return resp.output_text or ""

    def flush(self, timeout: float) -> None:
        """Send queued traces, waiting at most `timeout` seconds. No-op without tracing; never raises."""
        if self.tracer is None or timeout <= 0:
            return
        try:
            self.tracer.flush(timeout=timeout)
        except Exception:                                  # noqa: BLE001 - tracing must not affect replies
            log.warning("langsmith flush failed", exc_info=True)


def tracing_enabled() -> bool:
    return bool(os.environ.get("LANGSMITH_API_KEY")) and \
        os.environ.get("LANGSMITH_TRACING", "").strip().lower() in ("1", "true", "yes")


def _maybe_trace(client, model: str, effort: str | None):
    """-> (client wrapped for LangSmith, langsmith Client) when tracing is on, else (client, None)."""
    if not tracing_enabled():
        return client, None
    try:
        from langsmith import Client
        from langsmith.wrappers import wrap_openai
        tracer = Client()
        meta = {"service": "escalation-service", "llm_model": model, "reasoning_effort": effort or "default"}
        return wrap_openai(client, tracing_extra={"client": tracer, "tags": ["reply"], "metadata": meta}), tracer
    except Exception:                                      # noqa: BLE001 - no langsmith: untraced, still works
        log.warning("langsmith tracing unavailable; calling OpenAI untraced", exc_info=True)
        return client, None


_DEFAULT_LLM: dict = {}


def default_llm():
    """The env-configured LLM, or None when disabled. Cached per instance."""
    if os.environ.get("LLM_PROVIDER", "").lower() != "openai":
        return None
    key, model = os.environ.get("OPENAI_API_KEY"), os.environ.get("LLM_MODEL")
    if not key or not model:
        return None
    effort = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower() or None
    cache_key = (key[-6:], model, effort)
    if cache_key not in _DEFAULT_LLM:
        _DEFAULT_LLM.clear()
        _DEFAULT_LLM[cache_key] = OpenAIResponder(model, key, timeout=_env_float("LLM_TIMEOUT_S", 4.0),
                                                  max_output_tokens=int(_env_float("LLM_MAX_OUTPUT_TOKENS", 300)),
                                                  reasoning_effort=effort)
    return _DEFAULT_LLM[cache_key]


def load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def llm_input(prediction: dict, fields: dict | None, tool: dict | None, draft: str) -> str:
    answers = [fill_placeholders(m.get("text", ""), fields) for m in (prediction.get("matches") or [])[:3]]
    payload = {
        "customer_message": prediction.get("query", ""),
        "intent": prediction.get("intent"),
        "escalate": bool(prediction.get("escalate")),
        "draft_reply": draft,
        "retrieved_answers": [_trim(a, 600) for a in answers if a],
        "tool_result": tool.get("result") if tool else None,
        "order_number": (fields or {}).get("order_number"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


def _cap_check(redis) -> str | None:
    """Reserve one LLM call. Returns a fallback reason when a cap is hit, else None."""
    now = datetime.now(timezone.utc)
    ip = CLIENT_IP.get()
    if ip:
        k = f"llm_rl:{ip}:{now:%Y%m%d%H%M}"
        n = redis.incr(k)
        if n == 1:
            redis.expire(k, 120)
        if n > int(_env_float("LLM_PER_IP_PER_MIN", 5)):
            return "rate_cap"
    k = f"llm_calls:{now:%Y-%m-%d}"
    n = redis.incr(k)
    if n == 1:
        redis.expire(k, 2 * 24 * 3600)
    if n > int(_env_float("LLM_DAILY_CAP", 300)):
        redis.decr(k)                                     # keep calls_today = calls actually made
        return "daily_cap"
    return None


def _call_llm(llm, system: str, user: str) -> tuple[str | None, str | None]:
    """-> (text, None) or (None, reason). Hard timeout even if the client itself hangs."""
    fut = _EXECUTOR.submit(contextvars.copy_context().run, llm, system, user)   # TRACE_META reaches the worker
    try:
        return fut.result(timeout=_env_float("LLM_TIMEOUT_S", 4.0)), None
    except concurrent.futures.TimeoutError:
        fut.cancel()
        return None, "timeout"
    except Exception as exc:                               # noqa: BLE001
        if "timeout" in type(exc).__name__.lower():
            return None, "timeout"
        log.warning("llm call failed: %s", type(exc).__name__)
        return None, "error"


def _record(redis, outcome: str, tool: dict | None) -> None:
    if redis is None:
        return
    try:
        fields = [f"llm:{outcome}" if outcome == "ok" else f"llm:fallback:{outcome}"]
        if tool and tool.get("name"):
            fields.append(f"tool:{tool['name']}")
        for f in fields:
            redis.hincrby("metrics", f, 1)
    except Exception:
        log.exception("reply metrics failed")


def _trace_meta(prediction: dict, tool: dict | None) -> dict:
    """What a trace is filtered by in LangSmith. No customer identifiers (no IP, no order fields)."""
    model = prediction.get("model") or {}
    return {"intent": prediction.get("intent"), "escalate": bool(prediction.get("escalate")),
            "probability": prediction.get("probability"), "model_version": model.get("version"),
            "tool": (tool or {}).get("name")}


# ============================================================================ contract function
def build_reply(prediction: dict, fields: dict, tool: dict | None, redis, llm=None) -> dict:
    """-> {"reply": str, "reply_path": "template"|"llm", "fallback_reason": str|None}. Never raises."""
    try:
        prediction = prediction or {}
        draft = template_reply(prediction, fields, tool)
    except Exception:
        log.exception("template failed")
        draft = GENERIC
    reason = None
    text = None
    try:
        llm = llm if llm is not None else default_llm()
        if llm is None or redis is None:
            reason = "llm_disabled"
        else:
            reason = _cap_check(redis)
            if reason is None:
                token = TRACE_META.set(_trace_meta(prediction, tool))
                try:
                    text, reason = _call_llm(llm, load_prompt(), llm_input(prediction, fields, tool, draft))
                finally:
                    TRACE_META.reset(token)
                    flush = getattr(llm, "flush", None)
                    if flush is not None:
                        flush(_env_float("LANGSMITH_FLUSH_S", 0.5))
                if reason is None:
                    text = (text or "").strip()
                    if not text:
                        reason = "empty"
                    elif PLACEHOLDER_RE.search(text):
                        reason = "placeholder_leak"
    except Exception:
        log.exception("llm path failed")
        reason = "error"
    _record(redis, "ok" if reason is None else reason, tool)
    if reason is None:
        return {"reply": text, "reply_path": "llm", "fallback_reason": None}
    return {"reply": draft, "reply_path": "template", "fallback_reason": reason}
