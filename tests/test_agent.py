"""The support agent (src/agent) with a scripted fake LLM: routing, tool loop, round cap, fallbacks."""
import asyncio
import json

import pytest

from src.agent import graph as agent_graph
from src.agent import tools
from src.serving import llm
from src.serving.settings import Settings
from tests.test_service import make_model

MODEL = make_model()


def tool_call(name, args, i=0):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted(monkeypatch, replies):
    """Replace the LLM with a list of replies (dicts) or exceptions, returned in order."""
    seen = []

    async def fake(settings, messages, tools_=None):
        seen.append({"messages": list(messages), "tools": tools_})
        r = replies[len(seen) - 1]
        if isinstance(r, Exception):
            raise r
        return {"role": "assistant", **r}
    monkeypatch.setattr(llm, "complete", fake)
    return seen


def run(query, settings, escalate=False):
    gate = MODEL.predict([query])[0] | {"escalate": escalate}
    return asyncio.run(agent_graph.answer(agent_graph.build(), MODEL, settings, query, gate))


@pytest.fixture
def settings(tmp_path):
    return Settings(llm_enabled=True, tickets_path=str(tmp_path / "tickets.jsonl"), agent_max_tool_rounds=3)


def test_escalation_opens_a_ticket_without_the_llm(settings, monkeypatch):
    scripted(monkeypatch, [])                                 # any LLM call would fail the test
    out = run("talk to a human agent", settings, escalate=True)
    assert out["source"] == "handoff" and out["ticket_id"].startswith("T-")
    ticket = json.loads(open(settings.tickets_path, encoding="utf-8").read())
    assert ticket["ticket_id"] == out["ticket_id"] and ticket["priority"] == "high"


def test_tool_loop_then_grounded_answer(settings, monkeypatch):
    seen = scripted(monkeypatch, [{"content": None, "tool_calls": [tool_call("search_kb", {"query": "refund"})]},
                                  {"content": "You can get a refund from your account page."}])
    out = run("how do i get a refund", settings)
    assert out["source"] == "llm" and "refund" in out["answer"]
    assert out["tool_calls"] == [{"tool": "search_kb", "args": {"query": "<6 chars>"}, "ok": True}]
    tool_msg = seen[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "results" in json.loads(tool_msg["content"])


def test_order_lookup_is_deterministic_and_validated():
    assert tools.lookup_order("12345") == tools.lookup_order("#12345")
    assert "error" in tools.lookup_order("12; drop table")


def test_round_cap_forces_an_answer(settings, monkeypatch):
    loop = {"content": None, "tool_calls": [tool_call("lookup_order", {"order_id": "12345"})]}
    seen = scripted(monkeypatch, [loop, loop, loop, {"content": "Your order is on its way."}])
    out = run("where is order 12345", settings)
    assert out["answer"] == "Your order is on its way." and len(out["tool_calls"]) == 3
    assert seen[-1]["tools"] is None                          # last call: tools withheld, must answer


def test_llm_unavailable_falls_back_to_the_best_kb_answer(settings, monkeypatch):
    scripted(monkeypatch, [llm.LLMUnavailable("circuit open")])
    out = run("how do i get a refund", settings)
    assert out["source"] == "extractive" and out["answer"] == MODEL.predict(["how do i get a refund"])[0][
        "top_matches"][0]["text"]


def test_bad_tool_calls_are_returned_to_the_llm_as_errors(settings, monkeypatch):
    bad = {"id": "x", "type": "function", "function": {"name": "delete_everything", "arguments": "{not json"}}
    seen = scripted(monkeypatch, [{"content": None, "tool_calls": [bad]}, {"content": "Sorry, let me help."}])
    out = run("hello", settings)
    assert out["tool_calls"][0] == {"tool": "delete_everything", "args": {}, "ok": False}
    assert "unknown tool" in seen[1]["messages"][-1]["content"]


def test_openai_request_uses_reasoning_model_parameters():
    s = Settings(llm_base_url="https://api.openai.com/v1", llm_model="gpt-5-nano", llm_reasoning_effort="minimal",
                 openai_api_key="sk-test", llm_api_key="ollama")
    body = llm.request_body(s, [{"role": "user", "content": "hi"}], tools.SPECS)
    assert "max_completion_tokens" in body and "temperature" not in body and body["reasoning_effort"] == "minimal"
    assert s.llm_key == "sk-test"
    local = llm.request_body(Settings(llm_base_url="http://localhost:11434/v1", llm_model="llama3.2:3b"), [{"role": "user", "content": "hi"}], None)
    assert "max_tokens" in local and "tools" not in local


# ---------------------------------------------------------------- review regressions
def test_model_that_keeps_calling_tools_past_the_cap_gets_extractive_not_500(settings, monkeypatch):
    loop = {"content": None, "tool_calls": [tool_call("lookup_order", {"order_id": "12345"})]}
    scripted(monkeypatch, [loop] * 10)                         # ignores the withheld tools, keeps asking
    out = run("where is order 12345", settings)
    assert out["source"] == "extractive" and len(out["tool_calls"]) == settings.agent_max_tool_rounds


def test_high_round_cap_does_not_hit_the_recursion_limit(tmp_path, monkeypatch):
    s = Settings(llm_enabled=True, tickets_path=str(tmp_path / "t.jsonl"), agent_max_tool_rounds=12)
    loop = {"content": None, "tool_calls": [tool_call("lookup_order", {"order_id": "12345"})]}
    scripted(monkeypatch, [loop] * 12 + [{"content": "done"}])
    assert run("where is order 12345", s)["answer"] == "done"


def test_empty_llm_reply_is_never_sent_to_the_customer(settings, monkeypatch):
    scripted(monkeypatch, [{"content": ""}])                   # reasoning model spent its budget thinking
    out = run("how do i get a refund", settings)
    assert out["source"] == "extractive" and out["answer"]


def test_handoff_survives_a_helpdesk_write_failure(tmp_path, monkeypatch):
    blocked = tmp_path / "a_file"
    blocked.write_text("x")
    s = Settings(tickets_path=str(blocked / "tickets.jsonl"))  # parent is a file -> OSError
    scripted(monkeypatch, [])
    out = run("talk to a human agent", s, escalate=True)
    assert out["source"] == "handoff" and out["ticket_id"] is None and "support team" in out["answer"]


def test_invalid_ticket_priority_is_rejected():
    assert "error" in tools.run("create_ticket", {"summary": "x", "priority": "urgent!!"}, MODEL, "unused")
