"""serving/reply.py: placeholder filling, template reply, LLM fallbacks and caps. Owner: B.

The OpenAI client is always faked: no network, no key, no cost.
"""
import json
import re
import time
from pathlib import Path

import fakeredis
import pytest

from serving import reply, tools

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = json.loads((Path(__file__).parent / "fixtures" / "kb_placeholder_samples.json")
                     .read_text(encoding="utf-8"))["samples"]
BRACES = re.compile(r"\{\{|\}\}")


def pred(escalate=False, intent="track_order", text="Your order {{Order Number}} is on its way.", query="where is my order"):
    return {"query": query, "escalate": escalate, "intent": intent, "probability": 0.1, "threshold": 0.37,
            "matches": [{"kb_id": "kb1", "intent": intent, "text": text, "score": 0.9},
                        {"kb_id": "kb2", "intent": intent, "text": "Visit {{Website URL}}.", "score": 0.8},
                        {"kb_id": "kb3", "intent": intent, "text": "Call {{Customer Support Phone Number}}.", "score": 0.7}]}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(autouse=True)
def llm_env(monkeypatch):
    for k in ("LLM_PROVIDER", "OPENAI_API_KEY", "LLM_MODEL", "LLM_DAILY_CAP", "LLM_PER_IP_PER_MIN", "LLM_TIMEOUT_S"):
        monkeypatch.delenv(k, raising=False)
    reply._DEFAULT_LLM.clear()


# ============================================================================ placeholders
@pytest.mark.parametrize("fields", [{}, {"order_number": "A1002"}])
def test_every_real_placeholder_is_filled(fields):
    """All 391 distinct placeholders of the dataset, incl. nested ones and stray braces."""
    for s in SAMPLES:
        out = reply.fill_placeholders(s["text"], fields)
        assert not BRACES.search(out), (s["text"][:120], out[:200])
        assert out.strip()


def test_full_dataset_if_available():
    path = ROOT / "data" / "interim" / "validated.parquet"
    if not path.exists():
        pytest.skip("validated.parquet not pulled (dvc pull)")
    import pandas as pd
    for t in pd.read_parquet(path)["response"]:
        assert not BRACES.search(reply.fill_placeholders(t, {}))


@pytest.mark.parametrize("text,fields,want", [
    ("You want to cancel order {{Order Number}}.", {"order_number": "A1001"}, "You want to cancel order A1001."),
    ("You want to cancel order {{Order Number}}.", {}, "You want to cancel your order."),
    ("for the order number {{Order Number}} {{Order Number}}.", {}, "for your order."),
    ("Please provide the {{Order Number}} or {{Tracking Number}}?", {}, "Please provide the order number or tracking number?"),
    ("Use the Live Chat on our {{Website URL}}.", {}, "Use the Live Chat on our website."),
    ("visit our website at {{Website URL}} and log in", {}, "visit our website and log in"),
    ("the invoice from {{Salutation}} {{Client Last Name}}, {{Person Name}}. Next", {}, "the invoice from the account holder. Next"),
    ("a refund of {{Currency Symbol}}{{Refund Amount}}.", {}, "a refund of the amount."),
    ("go to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section", {}, "go to the 'Order History' section"),
    ("open the '{{Order Status}}' section", {}, "open the 'Order Status' section"),
    ("call {{Customer Support Phone Number}} during {{Customer Support Hours}}", {}, "call our support line during business hours"),
    ("click {{Upgrade to {{Account Type}}}} now", {}, "click Upgrade to Premium now"),
    ("delivery within {{Date Range}} business days", {}, "delivery within a few business days"),
    ('go to "{{Order Status}}" or "{{Order Status}}"', {}, 'go to "Order Status"'),
    ("details of bill #{{Invoice Number}}.", {}, "details of your bill."),
])
def test_fill_examples(text, fields, want):
    assert reply.fill_placeholders(text, fields) == want


def test_order_number_field_is_used_not_invented():
    out = reply.fill_placeholders("Order {{Order Number}} and invoice {{Invoice Number}}", {"order_number": "A1003"})
    assert "A1003" in out and "invoice" in out.lower() and not BRACES.search(out)


# ============================================================================ template path
def test_template_tool_answer_replaces_generic_kb_text():
    tool = tools.run_tool("track_order", False, {"order_number": "A1002"})
    text = reply.template_reply(pred(), {"order_number": "A1002"}, tool)
    assert text == "Order A1002 has shipped with DHL and is expected by 2026-12-09. " + reply.CLOSING


def test_template_unresolved_tool_keeps_kb_guidance():
    text = reply.template_reply(pred(), {}, tools.run_tool("track_order", False, {}))
    assert text.startswith("If you share your order number") and "your order is on its way" in text.lower()


def test_template_without_tool_uses_kb_answer():
    assert reply.template_reply(pred(intent="check_invoice"), {"order_number": "A1"}, None) == "Your order A1 is on its way."


@pytest.mark.parametrize("intent,phrase", [("complaint", "sorry"), ("contact_human_agent", "connecting you"),
                                           ("payment_issue", "billing specialist"), ("delete_account", "can't be undone"),
                                           ("review", "support team")])
def test_template_escalated_is_handoff_without_kb_answer(intent, phrase):
    text = reply.template_reply(pred(escalate=True, intent=intent), {}, None)
    assert phrase in text and "ticket number" in text and "on its way" not in text


@pytest.mark.parametrize("intent,number", [(i, n) for i in tools.INTENT_TO_TOOL for n in
                                           ("A1001", "A1002", "A1003", "A1004", "A1005", "A1008", "Z9", "", "bad!!")])
def test_every_tool_outcome_has_a_clean_sentence(intent, number):
    tool = tools.run_tool(intent, False, {"order_number": number})
    s = reply.tool_sentence(tool)
    assert s and not BRACES.search(s) and "None" not in s


def test_template_without_matches_is_generic():
    assert reply.template_reply({"escalate": False, "matches": []}, {}, None) == reply.GENERIC


def test_long_kb_answer_is_trimmed_at_sentence():
    text = reply.template_reply(pred(text="This is a sentence. " * 100), {}, None)
    assert len(text) <= reply.MAX_KB_CHARS and text.endswith(".")


# ============================================================================ LLM path
class FakeLLM:
    def __init__(self, out="Your order A1002 is on its way with DHL.", exc=None, sleep=0.0):
        self.out, self.exc, self.sleep, self.calls = out, exc, sleep, []

    def __call__(self, system, user):
        self.calls.append((system, user))
        if self.sleep:
            time.sleep(self.sleep)
        if self.exc:
            raise self.exc
        return self.out


def test_llm_disabled_by_default_uses_template(r):
    out = reply.build_reply(pred(), {}, None, r)
    assert out["reply_path"] == "template" and out["fallback_reason"] == "llm_disabled"
    assert r.hget("metrics", "llm:fallback:llm_disabled") == "1"


def test_llm_ok_path_and_input(r):
    llm = FakeLLM()
    out = reply.build_reply(pred(), {"order_number": "A1002"}, None, r, llm=llm)
    assert out == {"reply": "Your order A1002 is on its way with DHL.", "reply_path": "llm", "fallback_reason": None}
    system, user = llm.calls[0]
    assert "Never invent" in system                         # prompts/reply_v1.txt
    payload = json.loads(user)
    assert payload["draft_reply"] and payload["order_number"] == "A1002"
    assert not BRACES.search(user)                          # the LLM only sees filled text
    assert r.hget("metrics", "llm:ok") == "1"


class OpenAITimeout(Exception):
    pass


@pytest.mark.parametrize("llm,reason", [
    (FakeLLM(exc=RuntimeError("500")), "error"),
    (FakeLLM(exc=OpenAITimeout("slow")), "timeout"),
    (FakeLLM(out="   "), "empty"),
    (FakeLLM(out=None), "empty"),
    (FakeLLM(out="Your order {{Order Number}} ships soon."), "placeholder_leak"),
])
def test_llm_failures_fall_back_to_template(r, llm, reason):
    out = reply.build_reply(pred(), {}, None, r, llm=llm)
    assert out["reply_path"] == "template" and out["fallback_reason"] == reason
    assert out["reply"] == reply.template_reply(pred(), {}, None)
    assert r.hget("metrics", f"llm:fallback:{reason}") == "1"


def test_hard_timeout_even_if_client_hangs(r, monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "0.2")
    t0 = time.perf_counter()
    out = reply.build_reply(pred(), {}, None, r, llm=FakeLLM(sleep=2))
    assert out["fallback_reason"] == "timeout" and time.perf_counter() - t0 < 1.5


def test_daily_cap(r, monkeypatch):
    monkeypatch.setenv("LLM_DAILY_CAP", "2")
    llm = FakeLLM()
    paths = [reply.build_reply(pred(), {}, None, r, llm=llm)["fallback_reason"] for _ in range(4)]
    assert paths == [None, None, "daily_cap", "daily_cap"] and len(llm.calls) == 2
    key = [k for k in r.keys("llm_calls:*")][0]
    assert r.get(key) == "2" and 0 < r.ttl(key) <= 2 * 24 * 3600     # calls_today = calls made


def test_per_ip_cap_needs_client_ip(r, monkeypatch):
    monkeypatch.setenv("LLM_PER_IP_PER_MIN", "1")
    llm = FakeLLM()
    assert reply.build_reply(pred(), {}, None, r, llm=llm)["fallback_reason"] is None   # no IP: not limited
    token = reply.CLIENT_IP.set("1.2.3.4")
    try:
        got = [reply.build_reply(pred(), {}, None, r, llm=llm)["fallback_reason"] for _ in range(2)]
    finally:
        reply.CLIENT_IP.reset(token)
    assert got == [None, "rate_cap"]


def test_no_redis_means_no_llm():
    out = reply.build_reply(pred(), {}, None, None, llm=FakeLLM())
    assert out["fallback_reason"] == "llm_disabled"


def test_redis_errors_fall_back_quietly():
    class Broken:
        def __getattr__(self, name):
            def boom(*a, **k):
                raise ConnectionError("down")
            return boom
    out = reply.build_reply(pred(), {}, None, Broken(), llm=FakeLLM())
    assert out["reply_path"] == "template" and out["fallback_reason"] == "error"


def test_never_raises_on_garbage_prediction(r):
    for p in ({}, None, {"escalate": False, "matches": [{}]}, {"matches": "nope"}):
        out = reply.build_reply(p, None, None, r)
        assert set(out) == {"reply", "reply_path", "fallback_reason"} and out["reply"]


def test_tool_call_is_counted(r):
    tool = tools.run_tool("track_order", False, {"order_number": "A1002"})
    reply.build_reply(pred(), {}, tool, r)
    assert r.hget("metrics", "tool:get_order_status") == "1"


# ============================================================================ env-configured OpenAI client
def test_default_llm_needs_provider_key_and_model(monkeypatch):
    assert reply.default_llm() is None
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert reply.default_llm() is None                      # no model name: never hard-coded
    monkeypatch.setenv("LLM_MODEL", "some-small-model")
    pytest.importorskip("openai")
    llm = reply.default_llm()
    assert isinstance(llm, reply.OpenAIResponder) and llm.model == "some-small-model"


def test_openai_responder_uses_responses_api():
    calls = {}

    class Resp:
        output_text = "hello"

    class Responses:
        def create(self, **kw):
            calls.update(kw)
            return Resp()

    class Client:
        responses = Responses()

    llm = reply.OpenAIResponder("m", client=Client(), max_output_tokens=123)
    assert llm("sys", "usr") == "hello"
    assert calls == {"model": "m", "instructions": "sys", "input": "usr", "max_output_tokens": 123}


def test_openai_responder_sends_reasoning_effort_only_when_set():
    calls = []

    class Resp:
        output_text = "hi"

    class Responses:
        def create(self, **kw):
            calls.append(kw)
            return Resp()

    class Client:
        responses = Responses()

    reply.OpenAIResponder("m", client=Client(), reasoning_effort="none")("s", "u")
    reply.OpenAIResponder("m", client=Client(), reasoning_effort="")("s", "u")
    assert calls[0]["reasoning"] == {"effort": "none"}
    assert "reasoning" not in calls[1]                       # gpt-4o-mini rejects the parameter


def test_default_llm_reads_reasoning_effort(monkeypatch):
    pytest.importorskip("openai")
    for k, v in {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test", "LLM_MODEL": "m",
                 "LLM_REASONING_EFFORT": " None "}.items():
        monkeypatch.setenv(k, v)
    assert reply.default_llm().reasoning_effort == "none"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "")
    assert reply.default_llm().reasoning_effort is None       # cache keyed on the setting


# ============================================================================ LangSmith tracing (optional)
class _RecordingClient:
    """Fake OpenAI client: records the kwargs of responses.create."""

    def __init__(self, text="Your order is on its way."):
        self.calls = []
        outer = self

        class Responses:
            def create(self, **kw):
                outer.calls.append(kw)
                return type("R", (), {"output_text": text})()

        self.responses = Responses()


class _FakeTracer:
    def __init__(self, fail=False):
        self.flushes, self.fail = [], fail

    def flush(self, timeout=None):
        self.flushes.append(timeout)
        if self.fail:
            raise RuntimeError("langsmith down")


@pytest.fixture
def fake_langsmith(monkeypatch):
    """A stand-in `langsmith` package: Client() and wrappers.wrap_openai, recording what they get."""
    import sys
    import types
    seen = {}
    pkg, wrappers = types.ModuleType("langsmith"), types.ModuleType("langsmith.wrappers")
    pkg.Client = lambda: seen.setdefault("tracer", _FakeTracer())

    def wrap_openai(client, tracing_extra=None):
        seen["tracing_extra"] = tracing_extra
        return client

    wrappers.wrap_openai = wrap_openai
    pkg.wrappers = wrappers
    monkeypatch.setitem(sys.modules, "langsmith", pkg)
    monkeypatch.setitem(sys.modules, "langsmith.wrappers", wrappers)
    return seen


@pytest.mark.parametrize("env", [{}, {"LANGSMITH_API_KEY": "k"}, {"LANGSMITH_TRACING": "true"},
                                 {"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}])
def test_tracing_is_off_unless_flag_and_key(monkeypatch, fake_langsmith, env):
    for k in ("LANGSMITH_API_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    c = object()
    assert reply._maybe_trace(c, "m", None) == (c, None)
    assert "tracing_extra" not in fake_langsmith


def test_tracing_on_wraps_the_client_with_tags_and_metadata(monkeypatch, fake_langsmith):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "k")
    c = object()
    wrapped, tracer = reply._maybe_trace(c, "gpt-x", "none")
    assert wrapped is c and tracer is fake_langsmith["tracer"]
    extra = fake_langsmith["tracing_extra"]
    assert extra["client"] is tracer and extra["tags"] == ["reply"]
    assert extra["metadata"] == {"service": "escalation-service", "llm_model": "gpt-x", "reasoning_effort": "none"}


def test_tracing_setup_failure_falls_back_to_untraced(monkeypatch):
    import sys
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "k")
    monkeypatch.setitem(sys.modules, "langsmith", None)          # import fails
    c = object()
    assert reply._maybe_trace(c, "m", None) == (c, None)


def test_traced_call_carries_request_metadata_and_flushes_bounded(r, monkeypatch):
    monkeypatch.setenv("LANGSMITH_FLUSH_S", "0.25")
    client = _RecordingClient()
    llm = reply.OpenAIResponder("m", client=client)
    llm.tracer = _FakeTracer()
    p = {**pred(intent="track_order"), "model": {"version": "5", "data_version": "d"}}
    out = reply.build_reply(p, {"order_number": "A1002"}, {"name": "order_status"}, r, llm=llm)
    assert out["reply_path"] == "llm"
    meta = client.calls[0]["langsmith_extra"]["metadata"]
    assert meta == {"intent": "track_order", "escalate": False, "probability": 0.1, "model_version": "5",
                    "tool": "order_status"}
    assert "A1002" not in json.dumps(meta)                       # no customer identifiers in trace metadata
    assert llm.tracer.flushes == [0.25]
    assert reply.TRACE_META.get() is None                        # reset after the call


def test_untraced_call_sends_no_langsmith_kwargs(r):
    client = _RecordingClient()
    llm = reply.OpenAIResponder("m", client=client)
    assert reply.build_reply(pred(), {}, None, r, llm=llm)["reply_path"] == "llm"
    assert "langsmith_extra" not in client.calls[0]              # the plain OpenAI client would reject it
    llm.flush(1.0)                                               # no tracer: no-op


def test_tracing_errors_never_change_the_reply(r, monkeypatch):
    monkeypatch.setenv("LANGSMITH_FLUSH_S", "0")
    client = _RecordingClient()
    llm = reply.OpenAIResponder("m", client=client)
    llm.tracer = _FakeTracer(fail=True)
    assert reply.build_reply(pred(), {}, None, r, llm=llm)["reply_path"] == "llm"
    assert llm.tracer.flushes == []                              # LANGSMITH_FLUSH_S=0: never waits
    monkeypatch.setenv("LANGSMITH_FLUSH_S", "0.1")
    assert reply.build_reply(pred(), {}, None, r, llm=llm)["reply_path"] == "llm"   # flush raises: swallowed
    assert llm.tracer.flushes == [0.1]
