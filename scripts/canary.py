"""Post-promotion canary: 100 fixed, labelled queries against the live service. Owner: B.

    python scripts/canary.py --url https://<app>.vercel.app --n 100 [--expect-version 5] [--out reports/canary.json]
    python scripts/canary.py build      # (re)build scripts/assets/canary_queries.json from the test split

Fails (exit 1) when any bound is out of range, which makes retrain.yml roll back:
  - error rate (non-200 or unreachable) above --max-error-rate (default 0.02);
  - agreement of the escalate decision with the true label below --min-agreement (default 0.85);
  - recall on the true escalations below --min-recall (default 0.80): missing a customer who needs a human
    is the expensive mistake;
  - /health reports a different model version than --expect-version (the promotion did not take effect).
Start-up noise is not a failure: before measuring, --warmup requests (default: one per worker) wake the
instances (encoder load, head download), and a request that fails with a connection error, 429 or 5xx is
retried once (--retries) after a short pause. A model or deployment that is really broken still fails.
The queries come from the clean test split (never trained on). /predict is used, so no OpenAI calls.
Standard library only, except `build` (pandas). Set VERCEL_AUTOMATION_BYPASS_SECRET for a protected URL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "scripts" / "assets" / "canary_queries.json"


def request(base: str, method: str, path: str, body: dict | None = None, timeout: float = 30.0):
    headers = {"Accept": "application/json", "User-Agent": "escalation-canary"}
    if os.environ.get("VERCEL_AUTOMATION_BYPASS_SECRET"):
        headers["x-vercel-protection-bypass"] = os.environ["VERCEL_AUTOMATION_BYPASS_SECRET"]
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode("utf-8", "replace")


def load_queries(path: Path = QUERIES, n: int | None = None) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))["queries"]
    return rows[:n] if n else rows


def transient(status: int) -> bool:
    """Worth one retry: unreachable / timed out (0), rate limited, or a server error."""
    return status == 0 or status == 429 or status >= 500


def predict(base: str, query: str) -> tuple[int, object]:
    try:
        return request(base, "POST", "/predict", {"query": query})
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)


def warmup(base: str, n: int) -> int:
    """n concurrent /predict calls that are not scored: they start the instances. -> how many answered 200."""
    if n <= 0:
        return 0
    with ThreadPoolExecutor(max_workers=n) as pool:
        return sum(s == 200 for s, _ in pool.map(lambda _: predict(base, "where is my order"), range(n)))


def score(base: str, rows: list[dict], workers: int = 4, retries: int = 1, retry_delay: float = 1.0) -> list[dict]:
    """-> one result per query: {"label", "status", "escalate" or None, "latency_s", "attempts"}"""
    def one(row):
        t0 = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            status, body = predict(base, row["query"])
            if not transient(status) or attempts > retries:
                break
            time.sleep(retry_delay)
        esc = body.get("escalate") if status == 200 and isinstance(body, dict) else None
        return {"label": int(row["label_escalate"]), "status": status, "attempts": attempts,
                "escalate": None if esc is None else int(bool(esc)), "latency_s": time.perf_counter() - t0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, rows))


def evaluate(results: list[dict], health_version: str | None, expect_version: str | None,
             max_error_rate: float, min_agreement: float, min_recall: float) -> dict:
    n = len(results)
    ok = [r for r in results if r["escalate"] is not None]
    error_rate = (n - len(ok)) / n if n else 1.0
    agreement = sum(r["escalate"] == r["label"] for r in ok) / len(ok) if ok else 0.0
    pos = [r for r in ok if r["label"] == 1]
    recall = sum(r["escalate"] for r in pos) / len(pos) if pos else 0.0
    lat = sorted(r["latency_s"] for r in ok)
    checks = {
        "error_rate": {"value": round(error_rate, 4), "bound": f"<= {max_error_rate}", "ok": error_rate <= max_error_rate},
        "agreement": {"value": round(agreement, 4), "bound": f">= {min_agreement}", "ok": agreement >= min_agreement},
        "recall_escalate": {"value": round(recall, 4), "bound": f">= {min_recall}", "ok": recall >= min_recall},
    }
    if expect_version is not None:
        checks["model_version"] = {"value": health_version, "bound": f"== {expect_version}",
                                   "ok": str(health_version) == str(expect_version)}
    return {
        "passed": all(c["ok"] for c in checks.values()),
        "n": n, "n_escalate_labels": sum(r["label"] for r in results),
        "checks": checks,
        "latency_p50_s": round(lat[len(lat) // 2], 3) if lat else None,
        "latency_p95_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3) if lat else None,
        "model_version": health_version,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build(out: Path = QUERIES, n_pos: int = 30, n_neg: int = 70, seed: int = 42) -> int:
    """Fixed canary set from the clean test split: 30 escalations + 70 non-escalations, shuffled."""
    import pandas as pd

    test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    pos = test[test.label_escalate == 1].sample(n_pos, random_state=seed)
    neg = test[test.label_escalate == 0].sample(n_neg, random_state=seed)
    rows = pd.concat([pos, neg]).sample(frac=1, random_state=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"source": "data/processed/test.parquet (clean test split, never trained on)", "seed": seed,
           "queries": [{"row_id": int(r.row_id), "query": r.query, "intent": r.intent,
                        "label_escalate": int(r.label_escalate)} for r in rows.itertuples()]}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"canary set: {len(rows)} queries ({n_pos} escalations) -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["build"]:
        return build()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--expect-version", default=None, help="model version /health must report")
    ap.add_argument("--max-error-rate", type=float, default=0.02)
    ap.add_argument("--min-agreement", type=float, default=0.85)
    ap.add_argument("--min-recall", type=float, default=0.80)
    ap.add_argument("--out", default=None, help="write the report JSON here")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=None, help="unscored requests first (default: --workers)")
    ap.add_argument("--retries", type=int, default=1, help="retries per request on 0/429/5xx")
    a = ap.parse_args(argv)
    warmed = warmup(a.url, a.workers if a.warmup is None else a.warmup)

    try:
        status, health = request(a.url, "GET", "/health")
    except (urllib.error.URLError, OSError) as e:
        status, health = 0, str(e)
    version = health.get("model", {}).get("version") if status == 200 and isinstance(health, dict) \
        and isinstance(health.get("model"), dict) else None
    results = score(a.url, load_queries(n=a.n), workers=a.workers, retries=a.retries)
    report = evaluate(results, version, a.expect_version, a.max_error_rate, a.min_agreement, a.min_recall)
    report["url"] = a.url
    report["warmup_ok"] = warmed
    report["retried"] = sum(r["attempts"] > 1 for r in results)
    report["errors"] = dict(sorted(Counter(str(r["status"]) for r in results if r["escalate"] is None).items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, c in report["checks"].items():
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {name} = {c['value']} (needs {c['bound']})")
    print(f"canary: {'PASSED' if report['passed'] else 'FAILED'} on {report['n']} queries, "
          f"model v{version}, p95 {report['latency_p95_s']} s, {report['retried']} retried"
          + (f", errors by status {report['errors']}" if report["errors"] else ""))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
