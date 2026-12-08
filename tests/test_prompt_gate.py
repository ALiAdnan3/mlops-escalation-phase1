"""Prompt gate (B): fact checks, the fixed case set, and the pass/fail logic with a fake model and embedder."""
from __future__ import annotations

import json

import pytest

from src import prompt_gate as pg

CASES = pg.load_cases()


def same_vector(texts):            # every text identical -> similarity 1.0
    return [[1.0, 0.0] for _ in texts]


def draft_generate():
    """generate() that returns the template draft the service would fall back to, cut to the word cap
    the prompt asks the model for (tool facts come first in a draft, so they survive the cut)."""
    drafts = {}
    for c in CASES:
        _, _, _, draft, user = pg.case_context(c)
        drafts[user] = " ".join(draft.split()[:pg.MAX_WORDS])
    return lambda system, user: drafts[user]


# ------------------------------------------------------------------------------- the fixed set
def test_case_set_shape():
    ids = [c["id"] for c in CASES]
    assert len(CASES) == 30 and len(set(ids)) == 30
    assert sum(c["escalate"] for c in CASES) == 8
    for c in CASES:
        assert c["query"].strip() and c["reference"].strip() and c["matches"]
        assert "{{" not in c["query"], c["id"]                 # customers type values, not placeholders


def test_case_set_covers_every_tool_outcome():
    have = {(c["intent"], (c["fields"] or {}).get("order_number")) for c in CASES}
    assert set(pg.TOOL_CASES) <= have
    statuses = {pg.case_context(c)[2]["result"]["status"] for c in CASES if pg.case_context(c)[2]}
    assert {"shipped", "delivered", "rejected"} <= statuses


def test_customer_text_fills_the_order_number():
    q = pg.customer_text("where is order {{Order Number}} ?", {"order_number": "A1002"})
    assert q == "where is order A1002?"
    assert "{{" not in pg.customer_text("help with {{Account Type}} account", {})


# ------------------------------------------------------------------------------- fact checks
def test_invented_facts():
    given = "Order A1002 ships with DHL, ETA 2026-12-09. Refund 45.0 USD. Mail help@shop.example"
    assert pg.invented_facts("Order A1002 arrives 2026-12-09; refund $45.00 via help@shop.example.", given) == []
    bad = pg.invented_facts("Order A9999 arrives 2026-12-24, refund $60, call +1 555 010 9999, see https://x.io",
                            given)
    kinds = {b.split(":")[0] for b in bad}
    assert kinds == {"id", "date", "money", "phone", "url"}


@pytest.mark.parametrize("text", ["arrives 2026-12-09", "by December 9", "on 9th of December", "Dec. 9th"])
def test_date_present(text):
    assert pg.date_present("2026-12-09", text)


def test_date_absent():
    assert not pg.date_present("2026-12-09", "by December 19")
    assert not pg.date_present("not-a-date", "whatever")


def test_tool_facts_missing():
    shipped = {"result": {"status": "shipped", "eta": "2026-12-09"}}
    assert pg.tool_facts_missing(shipped, "It is on the way.") == ["eta 2026-12-09"]
    assert pg.tool_facts_missing(shipped, "Expected December 9.") == []
    requested = {"result": {"status": "requested", "amount": 89.0}}
    assert pg.tool_facts_missing(requested, "Your refund is pending.") == ["amount 89.0"]
    assert pg.tool_facts_missing(requested, "Your $89.00 refund is pending.") == []
    rejected = {"result": {"status": "rejected", "amount": 45.0}}
    assert pg.tool_facts_missing(rejected, "It was rejected.") == []     # no amount promised
    assert pg.tool_facts_missing(None, "anything") == []


def test_check_case():
    plain, esc = {"escalate": False}, {"escalate": True}
    assert pg.check_case(plain, "  ", "", None) == ["empty reply"]
    assert "placeholder braces" in pg.check_case(plain, "Hi {{Name}}", "", None)
    assert any("words" in e for e in pg.check_case(plain, "word " * (pg.MAX_WORDS + 1), "", None))
    assert pg.check_case(esc, "Please try restarting.", "", None) == ["escalated but no hand-off"]
    assert pg.check_case(esc, "Our team will get back to you shortly.", "", None) == []


def test_cosine():
    assert pg.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert pg.cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert pg.cosine([0, 0], [1, 1]) == 0.0


# ------------------------------------------------------------------------------- gate decision
def test_template_drafts_pass_the_hard_checks():
    """The fallback the service serves must pass the fact checks; otherwise the checks are wrong, not the
    prompt. The word cap applies to the model only (some KB answers are long lists)."""
    for c in CASES:
        _, _, tool, draft, user = pg.case_context(c)
        assert [e for e in pg.check_case(c, draft, user, tool) if "words" not in e] == [], c["id"]
    report = pg.run_gate(CASES, draft_generate(), same_vector, "system")
    assert [(r["id"], r["errors"]) for r in report["cases"] if r["errors"]] == []
    assert report["passed"] and report["mean_similarity"] == pytest.approx(1.0)
    assert report["latency_p95_s"] is not None and report["n_over_service_timeout"] == 0


def test_one_empty_reply_fails_the_gate():
    gen = draft_generate()
    target = pg.case_context(CASES[15])[4]
    report = pg.run_gate(CASES, lambda s, u: "" if u == target else gen(s, u), same_vector, "system")
    assert not report["passed"] and report["n_hard_failures"] == 1
    assert report["cases"][15]["errors"] == ["empty reply"]


def test_low_similarity_fails_the_gate():
    def orthogonal(texts):       # replies point one way, drafts and references the other
        n = len(texts) // 3
        return [[1.0, 0.0]] * n + [[0.0, 1.0]] * (2 * n)

    report = pg.run_gate(CASES, draft_generate(), orthogonal, "system")
    assert not report["passed"] and report["n_hard_failures"] == 0
    assert report["mean_similarity"] == 0.0 and len(report["low_similarity_cases"]) == 22
    assert report["mean_similarity_template"] == pytest.approx(1.0)


def test_invented_order_number_fails():
    gen = draft_generate()
    report = pg.run_gate(CASES, lambda s, u: gen(s, u) + " Your order Z-12345 is fine.", same_vector, "system")
    assert not report["passed"]
    assert all(any("invented id:Z-12345" in e for e in r["errors"]) for r in report["cases"])


# ------------------------------------------------------------------------------- CLI
def test_main_without_key_is_an_error(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "m")
    assert pg.main([]) == 2
    assert "ERROR" in capsys.readouterr().out


def test_main_api_failure_is_an_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "m")

    def boom(*a, **k):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(pg, "openai_backends", lambda model: (boom, same_vector))
    assert pg.main(["--out", str(tmp_path / "r.json")]) == 2
    assert "ConnectionError" in capsys.readouterr().out


def test_main_writes_report_and_last_line(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_REASONING_EFFORT", "none")
    monkeypatch.setattr(pg, "openai_backends", lambda model: (draft_generate(), same_vector))
    out = tmp_path / "r.json"
    assert pg.main(["--out", str(out)]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("prompt gate: PASSED on 30 cases with m;")     # CI shows this line
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model"] == "m" and report["reasoning_effort"] == "none"
    assert report["prompt"] == "prompts/reply_v1.txt"


def test_backends_use_the_service_responder(monkeypatch):
    openai = pytest.importorskip("openai")
    from serving.reply import OpenAIResponder

    monkeypatch.setattr(openai, "OpenAI", lambda **kw: type("C", (), {"kw": kw})())
    monkeypatch.setenv("LLM_REASONING_EFFORT", "none")
    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "250")
    generate, _ = pg.openai_backends("gpt-x")
    assert isinstance(generate, OpenAIResponder)                 # same request shape as production
    assert (generate.model, generate.max_output_tokens, generate.reasoning_effort) == ("gpt-x", 250, "none")
    assert generate.client.kw == {"timeout": 30.0, "max_retries": 2}
