"""Prompt gate: score the OpenAI reply path on 30 fixed cases before a prompt change merges. Owner: B.

    python -m src.prompt_gate --out reports/prompt_gate.json        # needs OPENAI_API_KEY + LLM_MODEL
    python -m src.prompt_gate build                                 # rebuild prompts/gate_set_v1.json

The prompt (prompts/reply_v1.txt) is a versioned, gated artifact like the model. Each case is built the
way the service builds it (serving/reply.py: template draft, filled KB answers, tool result), sent to the
configured model, and checked:

  hard checks (any failure fails the gate)
    - a non-empty reply, no {{placeholder}} braces, at most MAX_WORDS words;
    - no invented facts: every order/tracking number, date, amount, email, URL or phone number in the reply
      must appear in the input the model was given;
    - tool facts kept: the ETA date and refund amount from the tool result appear in the reply;
    - escalated cases hand over (mention the team/agent/ticket) instead of solving the problem.
  quality (on the 22 non-escalated cases)
    - cosine similarity (OpenAI embeddings) between the reply and the Bitext reference answer: mean at
      least MIN_MEAN_SIM and every case at least MIN_CASE_SIM. The template draft's similarity is reported
      next to it for comparison.

Exit 0 pass, 1 fail, 2 error (no key, API unreachable). The main model gate never depends on this.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "prompts" / "gate_set_v1.json"
MAX_WORDS = 130            # the prompt asks for at most 120; small margin for counting differences
MIN_MEAN_SIM = 0.55        # calibrated on reply_v1 with the default model, see docs/ci_cd.md
MIN_CASE_SIM = 0.30
EMBED_MODEL = os.environ.get("PROMPT_GATE_EMBED_MODEL") or "text-embedding-3-small"
HANDOFF_WORDS = ("team", "agent", "colleague", "specialist", "representative", "human", "ticket", "follow up",
                 "get back to you", "in touch")

# ------------------------------------------------------------------------------- fact extraction
_PATTERNS = {
    "id": r"\b[A-Z]{1,3}-?\d{3,}\b|#\s?\d{3,}\b|\bT-\d{8}-[A-Z0-9]{6}\b",
    "date": r"\b\d{4}-\d{2}-\d{2}\b",
    "money": r"[$€£]\s?\d+(?:[.,]\d{1,2})?|\b\d+(?:[.,]\d{1,2})?\s?(?:USD|EUR|GBP|dollars?)\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "url": r"\bhttps?://\S+|\bwww\.\S+",
    "phone": r"(?<!\w)\+?\d[\d ().-]{7,}\d(?!\w)",
}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _numbers(s: str) -> set[float]:
    return {float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", s)}


def invented_facts(reply: str, given: str) -> list[str]:
    """Facts in the reply that are not in the given input (ids, dates, amounts, emails, URLs, phones)."""
    given_n, given_nums = _norm(given), _numbers(given)
    bad = []
    for kind, pat in _PATTERNS.items():
        for m in re.finditer(pat, reply, flags=re.I if kind in ("money", "email", "url") else 0):
            tok = m.group(0).strip().rstrip(".,;)")
            if kind == "money":
                if not (_numbers(tok) & given_nums):
                    bad.append(f"{kind}:{tok}")
            elif _norm(tok) not in given_n:
                bad.append(f"{kind}:{tok}")
    return bad


def date_present(iso: str, text: str) -> bool:
    """ISO date, or the same day written out ("December 9", "9 December", "Dec 9")."""
    if iso in text:
        return True
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return False
    month = MONTHS[d.month - 1]
    t = text.lower()
    for name in (month, month[:3]):
        if re.search(rf"\b{name}\.?\s+{d.day}(st|nd|rd|th)?\b", t) or re.search(rf"\b{d.day}(st|nd|rd|th)?\s+(of\s+)?{name}\b", t):
            return True
    return False


def tool_facts_missing(tool: dict | None, reply: str) -> list[str]:
    if not tool:
        return []
    r, missing = tool.get("result") or {}, []
    if r.get("eta") and r.get("status") in ("processing", "shipped") and not date_present(r["eta"], reply):
        missing.append(f"eta {r['eta']}")
    if "amount" in r and r.get("status") in ("requested", "approved", "paid") and float(r["amount"]) not in _numbers(reply):
        missing.append(f"amount {r['amount']}")
    return missing


def check_case(case: dict, reply: str, given: str, tool: dict | None) -> list[str]:
    """Hard-check failures for one reply (empty list = pass)."""
    errs = []
    if not reply.strip():
        return ["empty reply"]
    if "{{" in reply or "}}" in reply:
        errs.append("placeholder braces")
    n_words = len(reply.split())
    if n_words > MAX_WORDS:
        errs.append(f"{n_words} words > {MAX_WORDS}")
    errs += [f"invented {x}" for x in invented_facts(reply, given)]
    errs += [f"tool fact missing: {x}" for x in tool_facts_missing(tool, reply)]
    if case["escalate"] and not any(w in reply.lower() for w in HANDOFF_WORDS):
        errs.append("escalated but no hand-off")
    return errs


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


# ------------------------------------------------------------------------------- running
def case_context(case: dict) -> tuple[dict, dict, dict | None, str, str]:
    """(prediction, fields, tool, draft, user_input) exactly as the service would build them."""
    from serving import reply, tools

    pred = {"query": case["query"], "intent": case["intent"], "escalate": case["escalate"],
            "matches": case["matches"]}
    fields = dict(case.get("fields") or {})
    tool = tools.run_tool(case["intent"], case["escalate"], fields)
    draft = reply.template_reply(pred, fields, tool)
    return pred, fields, tool, draft, reply.llm_input(pred, fields, tool, draft)


def run_gate(cases: list[dict], generate, embed, system: str) -> dict:
    """generate(system, user) -> str; embed(list[str]) -> list[vector]. Returns the report dict."""
    from serving.reply import fill_placeholders

    rows = []
    for case in cases:
        pred, fields, tool, draft, user = case_context(case)
        t0 = time.perf_counter()
        out = generate(system, user)
        rows.append({"id": case["id"], "intent": case["intent"], "escalate": case["escalate"],
                     "tool": tool["result"]["status"] if tool else None, "reply": out, "draft": draft,
                     "latency_s": round(time.perf_counter() - t0, 2),
                     "errors": check_case(case, out, user, tool),
                     "reference": fill_placeholders(case["reference"], fields)})
    scored = [r for r in rows if not r["escalate"] and r["reply"].strip()]
    if scored:
        vecs = embed([r["reply"] for r in scored] + [r["draft"] for r in scored] + [r["reference"] for r in scored])
        n = len(scored)
        for i, r in enumerate(scored):
            r["sim"] = round(cosine(vecs[i], vecs[2 * n + i]), 4)
            r["sim_template"] = round(cosine(vecs[n + i], vecs[2 * n + i]), 4)
    sims = [r["sim"] for r in scored]
    mean_sim = round(sum(sims) / len(sims), 4) if sims else 0.0
    mean_tpl = round(sum(r["sim_template"] for r in scored) / len(scored), 4) if scored else 0.0
    low = [r["id"] for r in scored if r["sim"] < MIN_CASE_SIM]
    hard = [r for r in rows if r["errors"]]
    passed = not hard and mean_sim >= MIN_MEAN_SIM and not low
    lat = sorted(r["latency_s"] for r in rows)
    timeout_s = float(os.environ.get("LLM_TIMEOUT_S", "4") or 4)
    return {
        "passed": passed, "n_cases": len(rows), "n_hard_failures": len(hard),
        "mean_similarity": mean_sim, "mean_similarity_template": mean_tpl,
        "min_similarity": min(sims) if sims else None, "low_similarity_cases": low,
        # informational: the service gives up after LLM_TIMEOUT_S and serves the template instead
        "latency_p50_s": lat[len(lat) // 2] if lat else None,
        "latency_p95_s": lat[max(0, math.ceil(0.95 * len(lat)) - 1)] if lat else None,
        "n_over_service_timeout": sum(x > timeout_s for x in lat), "service_timeout_s": timeout_s,
        "thresholds": {"min_mean_sim": MIN_MEAN_SIM, "min_case_sim": MIN_CASE_SIM, "max_words": MAX_WORDS},
        "cases": rows,
    }


def openai_backends(model: str, timeout: float = 30.0):
    """The service's own responder (same model, token cap and reasoning effort as production), with a
    longer timeout and retries: the gate judges the prompt, not the network."""
    from openai import OpenAI

    from serving.reply import OpenAIResponder

    client = OpenAI(timeout=timeout, max_retries=2)
    generate = OpenAIResponder(model, client=client,
                               max_output_tokens=int(float(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "300"))),
                               reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "").strip().lower() or None)

    def embed(texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    return generate, embed


# ------------------------------------------------------------------------------- building the fixed set
TOOL_CASES = [  # (intent, order number or None) covering every tool outcome in mock_orders.json
    ("track_order", "A1002"), ("track_order", "A1003"), ("track_order", None), ("delivery_period", "A1001"),
    ("cancel_order", "A1001"), ("cancel_order", "A1002"), ("get_refund", "A1003"), ("get_refund", "A1008"),
    ("track_refund", "A1004"), ("track_refund", "A1005"),
]


def customer_text(query: str, fields: dict) -> str:
    """Bitext queries contain {{placeholders}}; a real customer types values. The order number becomes the
    case's order number (as typed into the UI), other placeholders are filled with neutral wording."""
    from serving.reply import fill_placeholders

    order = fields.get("order_number")
    q = re.sub(r"\{\{\s*Order Number\s*\}\}", order or "", query, flags=re.I)
    q = fill_placeholders(q, {})
    return re.sub(r"\s+([?.!,])", r"", re.sub(r"\s{2,}", " ", q)).strip()


def build(out: Path = CASES, seed: int = 7) -> int:
    import pandas as pd

    proc = ROOT / "data" / "processed"
    test = pd.read_parquet(proc / "test.parquet")
    kb = pd.read_parquet(proc / "kb.parquet")
    refs = pd.read_parquet(ROOT / "data" / "interim" / "validated.parquet").set_index("row_id")["response"]

    def matches(intent: str, k: int = 3) -> list[dict]:
        rows = kb[kb.intent == intent].sample(k, random_state=seed)
        return [{"kb_id": str(r.kb_id), "intent": r.intent, "text": r.text, "score": round(0.86 - 0.04 * i, 2)}
                for i, r in enumerate(rows.itertuples())]

    picked, used = [], set()
    esc = test[test.label_escalate == 1]
    for intent, grp in esc.groupby("intent"):          # one per escalation intent (7), plus a second complaint
        picked.append((grp.sample(1, random_state=seed).iloc[0], True, None))
    extra = esc[(esc.intent == "complaint") & ~esc.row_id.isin([r.row_id for r, _, _ in picked])]
    picked.append((extra.sample(1, random_state=seed).iloc[0], True, None))
    for intent, order in TOOL_CASES:
        grp = test[(test.intent == intent) & ~test.row_id.isin(used)]
        row = grp.sample(1, random_state=seed + len(picked)).iloc[0]
        used.add(row.row_id)
        picked.append((row, False, order))
    tool_intents = {i for i, _ in TOOL_CASES}
    others = test[(test.label_escalate == 0) & ~test.intent.isin(tool_intents) & test.intent.isin(set(kb.intent))]
    for intent in sorted(others.intent.unique())[:12]:
        picked.append((others[others.intent == intent].sample(1, random_state=seed).iloc[0], False, None))

    cases = []
    for i, (row, escalate, order) in enumerate(picked, 1):
        intent = row.intent
        fields = {"order_number": order} if order else {}
        cases.append({"id": f"c{i:02d}", "row_id": int(row.row_id), "query": customer_text(row.query, fields),
                      "intent": intent,
                      "escalate": escalate, "fields": fields,
                      "matches": matches(intent) if intent in set(kb.intent) else matches("contact_customer_service"),
                      "reference": refs[row.row_id]})
    doc = {"version": 1, "source": "clean test split (queries), validated Bitext responses (references), KB",
           "seed": seed, "cases": cases}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"prompt gate set: {len(cases)} cases ({sum(c['escalate'] for c in cases)} escalated, "
          f"{sum(bool(c['fields']) for c in cases)} with an order number) -> {out}")
    return 0


def load_cases(path: Path = CASES) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["build"]:
        return build()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="reports/prompt_gate.json")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--prompt", type=Path, default=None, help="default: serving.reply.PROMPT_PATH")
    a = ap.parse_args(argv)

    model = os.environ.get("LLM_MODEL", "")
    if not os.environ.get("OPENAI_API_KEY") or not model:
        print("prompt gate: ERROR, OPENAI_API_KEY and LLM_MODEL must be set")
        return 2
    from serving import reply

    system = (a.prompt or reply.PROMPT_PATH).read_text(encoding="utf-8")
    try:
        generate, embed = openai_backends(model)
        report = run_gate(load_cases(a.cases), generate, embed, system)
    except Exception as exc:  # noqa: BLE001 - API down, bad key, quota: an error, not a failed prompt
        print(f"prompt gate: ERROR {type(exc).__name__}: {str(exc)[:200]}")
        return 2
    report.update(model=model, embed_model=EMBED_MODEL,
                  reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "").strip().lower() or None,
                  prompt=str((a.prompt or reply.PROMPT_PATH).relative_to(ROOT)).replace("\\", "/"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in report["cases"]:
        if r["errors"] or r["id"] in report["low_similarity_cases"]:
            print(f"FAIL {r['id']} {r['intent']}: {'; '.join(r['errors']) or 'similarity ' + str(r.get('sim'))}")
    print(f"prompt gate: {'PASSED' if report['passed'] else 'FAILED'} on {report['n_cases']} cases with {model}; "
          f"{report['n_hard_failures']} hard failure(s); mean similarity {report['mean_similarity']} "
          f"(template {report['mean_similarity_template']}, needs >= {MIN_MEAN_SIM}); "
          f"latency p95 {report['latency_p95_s']}s, {report['n_over_service_timeout']} over the service timeout")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
