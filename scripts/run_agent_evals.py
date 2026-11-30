"""Evaluate the support agent on the golden set (tests/evals/agent_golden.yaml).

    python scripts/run_agent_evals.py --mode stub          # deterministic, no API key (CI)
    python scripts/run_agent_evals.py --mode live --judge  # real LLM from .env (OPENAI_API_KEY) + LLM judge

What is measured (agent evals score the *path*, not only the final text):
  route_accuracy   did the escalation model send the case to a human / the bot as expected?
  tool_selection   were the expected tools called?                                   (live)
  must_contain     does the answer include the required facts?                       (live)
  groundedness     is the answer supported by the tool results? A lexical check (share of the answer's
                   content words found in the tool outputs), plus an LLM judge with a fixed rubric when
                   --judge is given. Judges are biased and only ~0.6-0.85 correlated with people, so the
                   judge is a second signal, not the gate.
  latency / tokens per case, for cost and speed regressions.
Writes reports/agent_evals.json and .md and exits 1 if any threshold is missed (the eval gate).

Stub mode replaces the LLM with simple rules (an order number -> lookup_order, otherwise search_kb, then
answer from the tool result). It checks the routing (real model), the graph, the tools and this
harness; only live mode says anything about the LLM's quality.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import graph as agent_graph  # noqa: E402
from src.serving import llm  # noqa: E402
from src.serving.settings import Settings  # noqa: E402
from src.training.model import EscalationModel  # noqa: E402

GOLDEN = Path("tests/evals/agent_golden.yaml")
STOP = set("the a an and or to of for in on at is are was be it this that with your you our we can will "
           "please from have has not but if then so as by into about more any all".split())
ORDER = re.compile(r"\b(?:[A-Z]{2}-\d{3,}|\d{4,})\b")


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9-]+", text.lower()) if len(w) > 3 and w not in STOP}


def lexical_groundedness(answer: str, evidence: str) -> float:
    words = content_words(answer)
    return 1.0 if not words else len(words & content_words(evidence)) / len(words)


def install_stub_llm() -> None:
    async def stub(settings, messages, tools_=None):
        last = messages[-1]
        if last["role"] == "tool":                     # answer from the tool result
            result = json.loads(last["content"])
            if "results" in result:
                return {"role": "assistant", "content": result["results"][0]["text"]}
            if "status" in result:
                return {"role": "assistant", "content": f"Order {result['order_id']} is {result['status']}."}
            return {"role": "assistant", "content": "Sorry, I couldn't find that."}
        query = messages[1]["content"]
        m = ORDER.search(query)
        name, args = ("lookup_order", {"order_id": m.group(0)}) if m else ("search_kb", {"query": query})
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
    llm.complete = stub


async def judge(settings: Settings, query: str, answer: str, evidence: str) -> dict:
    rubric = ("You grade a support bot's answer. Reply with JSON only: {\"grounded\": true|false, "
              "\"helpful\": 1-5}. grounded = every factual claim is supported by the EVIDENCE (tool outputs); "
              "helpful = how well it answers the QUESTION.")
    try:
        msg = await llm.complete(settings, [{"role": "system", "content": rubric},
                                            {"role": "user", "content": f"QUESTION: {query}\n"
                                             f"EVIDENCE: {evidence[:4000]}\nANSWER: {answer}"}])
        verdict = json.loads(re.search(r"\{.*\}", msg.get("content") or "", re.S).group(0))
    except (llm.LLMUnavailable, AttributeError, json.JSONDecodeError):
        return {"grounded": None, "helpful": None}
    grounded = verdict.get("grounded")                 # judges sometimes answer "true" as a string
    return {"grounded": grounded if isinstance(grounded, bool) else str(grounded).lower() == "true",
            "helpful": verdict.get("helpful")}


async def run_case(graph, model, settings, case: dict, use_judge: bool) -> dict:
    start = time.perf_counter()
    gate = model.predict([case["query"]])[0]
    tokens_before = sum(llm.LLM_TOKENS.labels(k)._value.get() for k in ("prompt", "completion"))
    out = await agent_graph.answer(graph, model, settings, case["query"], gate)
    route = "handoff" if gate["escalate"] else "answer"
    called = [c["tool"] for c in out.get("tool_calls") or []]
    evidence = " ".join(m["content"] for m in out.get("messages") or [] if m.get("role") == "tool")
    answer = out.get("answer") or ""
    row = {"id": case["id"], "route": route, "route_ok": route == case["route"], "source": out.get("source"),
           "tools": called, "answer": answer[:400],
           "latency_s": round(time.perf_counter() - start, 3)}
    if case["route"] == "answer" and route == "answer":
        row["tools_ok"] = set(case.get("tools", [])) <= set(called)
        row["contains_ok"] = all(s.lower() in answer.lower() for s in case.get("must_contain", []))
        if out.get("source") == "llm":
            row["grounded_lexical"] = round(lexical_groundedness(answer, evidence + " " + case["query"]), 3)
            if use_judge:
                row["judge"] = await judge(settings, case["query"], answer, evidence)
    row["tokens"] = int(sum(llm.LLM_TOKENS.labels(k)._value.get() for k in ("prompt", "completion")) - tokens_before)
    return row


def share(rows, key) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return round(sum(vals) / len(vals), 3) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stub", "live"], default="stub")
    ap.add_argument("--judge", action="store_true", help="also grade answers with the LLM (live mode)")
    ap.add_argument("--model-dir", default="models/champion")
    ap.add_argument("--out", default="reports/agent_evals")
    args = ap.parse_args()

    golden = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    tickets = Path(tempfile.mkdtemp()) / "tickets.jsonl"          # don't pollute the real mock helpdesk
    if args.mode == "stub":
        install_stub_llm()
        settings = Settings(llm_enabled=True, tickets_path=str(tickets))
    else:
        settings = Settings(llm_enabled=True, tickets_path=str(tickets))
        if settings.is_openai and not settings.openai_api_key and settings.llm_api_key in ("", "ollama"):
            print("live mode against OpenAI needs OPENAI_API_KEY in .env")
            return 2
        if settings.openai_api_key and not settings.is_openai:
            print(f"note: OPENAI_API_KEY is set but LLM_BASE_URL is {settings.llm_base_url}; "
                  "set LLM_BASE_URL=https://api.openai.com/v1 to use OpenAI")
    model = EscalationModel.load(args.model_dir)
    model.predict(["warm up"])                          # first call loads weights; keep it out of latency
    graph = agent_graph.build()

    async def run_all():
        return [await run_case(graph, model, settings, c, args.judge and args.mode == "live") for c in golden["cases"]]
    rows = asyncio.run(run_all())

    llm_rows = [r for r in rows if "grounded_lexical" in r]
    judged = [r["judge"]["grounded"] for r in rows if r.get("judge", {}).get("grounded") is not None]
    summary = {
        "mode": args.mode, "model": settings.llm_model if args.mode == "live" else "stub",
        "cases": len(rows),
        "route_accuracy": share(rows, "route_ok"),
        "tool_selection": share(rows, "tools_ok"),
        "must_contain": share(rows, "contains_ok"),
        "groundedness": (round(sum(r["grounded_lexical"] >= 0.6 for r in llm_rows) / len(llm_rows), 3)
                         if llm_rows else None),
        "judge_grounded": round(sum(judged) / len(judged), 3) if judged else None,
        "latency_p50_s": statistics.median(r["latency_s"] for r in rows),
        "latency_max_s": max(r["latency_s"] for r in rows),
        "tokens_total": sum(r["tokens"] for r in rows),
    }
    gated = ["route_accuracy", "groundedness"] + (["tool_selection", "must_contain"] if args.mode == "live" else [])
    # a gated metric that could not be computed is a failure (e.g. every LLM call failed -> no answers)
    failures = [f"{k} {summary[k]} < {golden['thresholds'][k]}" for k in gated
                if summary[k] is None or summary[k] < golden["thresholds"][k]]
    summary["gate"] = "PASS" if not failures else "FAIL: " + "; ".join(failures)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=2), encoding="utf-8")
    lines = [f"# Agent evals ({args.mode})", "", "| metric | value |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "| case | route ok | tools | ok | contains | grounded | latency s |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['id']} | {r['route_ok']} | {','.join(r['tools'])} | {r.get('tools_ok', '')} | "
              f"{r.get('contains_ok', '')} | {r.get('grounded_lexical', '')} | {r['latency_s']} |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
