"""Smoke test for a running service (Docker container in CI, the Vercel deployment in CD). Owner: B.

    python scripts/smoke_test.py --url http://localhost:8000
    python scripts/smoke_test.py --url https://<app>.vercel.app --ui

Checks the HTTP contract (docs/contracts.md section 2) with a handful of requests:
/health answers with a model, /predict returns a well-formed decision, blank input is a 422 (not a 500),
/reply returns text without {{placeholders}}, /metrics is closed without the token, and with --ui the page
is served. Standard library only, so it runs anywhere. Exit 0 pass, 1 fail.

Set VERCEL_AUTOMATION_BYPASS_SECRET to pass Vercel Deployment Protection on a protected URL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

QUERY = "where is my order A1002"


def request(base: str, method: str, path: str, body: dict | None = None, timeout: float = 30.0):
    """-> (status, parsed JSON or text). Network errors raise."""
    headers = {"Accept": "application/json", "User-Agent": "escalation-smoke-test"}
    bypass = os.environ.get("VERCEL_AUTOMATION_BYPASS_SECRET")
    if bypass:
        headers["x-vercel-protection-bypass"] = bypass
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    text = raw.decode("utf-8", "replace")
    try:
        return status, json.loads(text)
    except ValueError:
        return status, text


def wait_ready(base: str, attempts: int, delay: float) -> tuple[int, object]:
    """Retry /health through cold starts and container start-up (connection errors and 5xx)."""
    last: tuple[int, object] = (0, "no response")
    for i in range(attempts):
        try:
            last = request(base, "GET", "/health")
            if last[0] < 500:
                return last
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            last = (0, str(e))
        if i < attempts - 1:
            time.sleep(delay)
    return last


def check_prediction(p: object) -> list[str]:
    if not isinstance(p, dict):
        return ["prediction is not an object"]
    errs = []
    if not isinstance(p.get("escalate"), bool):
        errs.append("escalate is not a bool")
    prob = p.get("probability")
    if not isinstance(prob, (int, float)) or not 0 <= prob <= 1:
        errs.append(f"probability out of range: {prob!r}")
    if not isinstance(p.get("threshold"), (int, float)):
        errs.append("threshold missing")
    if not isinstance(p.get("intent"), str) or not p.get("intent"):
        errs.append("intent missing")
    if not isinstance(p.get("matches"), list) or not p["matches"]:
        errs.append("no matches")
    if not isinstance(p.get("model"), dict) or not p["model"].get("version"):
        errs.append("model version missing")
    return errs


def has_model(health: object) -> bool:
    model = health.get("model") if isinstance(health, dict) else None
    return isinstance(model, dict) and bool(model.get("version"))


def wait_model(base: str, status: int, health: object, model_wait: float, delay: float) -> tuple[int, object]:
    """Keep polling /health while it answers 200 without a model, for up to model_wait seconds.

    A fresh deployment downloads the head from the registry on start-up; DagsHub can take
    a minute or more, and /health reports 200 "degraded" until then."""
    deadline = time.monotonic() + model_wait
    while status == 200 and not has_model(health) and time.monotonic() < deadline:
        time.sleep(delay)
        try:
            status, health = request(base, "GET", "/health")
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            status, health = 0, str(e)
    return status, health


def call_ready(base: str, method: str, path: str, body: dict | None, wait: float, delay: float) -> tuple[int, object]:
    """One request, repeated while it answers 503 for up to `wait` seconds.

    On Vercel each new instance downloads its own head, so right after a deploy a request
    can land on an instance that is still loading (503 "model not ready")."""
    deadline = time.monotonic() + wait
    status, out = request(base, method, path, body)
    while status == 503 and time.monotonic() < deadline:
        time.sleep(delay)
        status, out = request(base, method, path, body)
    return status, out


def _detail(out: object) -> str:
    return str(out.get("detail")) if isinstance(out, dict) and "detail" in out else ""


def run(base: str, ui: bool = False, attempts: int = 10, delay: float = 3.0,
        model_wait: float = 0.0) -> list[tuple[str, bool, str]]:
    """-> [(check, passed, detail)]"""
    results: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))

    status, health = wait_ready(base, attempts, delay)
    if model_wait > 0:
        status, health = wait_model(base, status, health, model_wait, delay)
    add("GET /health is 200 with a model", status == 200 and has_model(health),
        f"status={status} body={str(health)[:200]}")
    if status != 200:
        return results  # the service is not up; the other checks would only repeat this failure

    status, body = call_ready(base, "POST", "/predict", {"query": QUERY}, model_wait, delay)
    errs = check_prediction(body) if status == 200 else [f"status={status} {_detail(body)}".strip()]
    add("POST /predict returns a decision", not errs, "; ".join(errs) or
        f"escalate={body['escalate']} p={body['probability']:.3f} intent={body['intent']}")

    status, body = request(base, "POST", "/predict", {"query": "   "})
    add("POST /predict blank query is 422", status == 422, f"status={status}")

    status, body = call_ready(base, "POST", "/reply", {"query": QUERY, "fields": {"order_number": "A1002"}},
                              model_wait, delay)
    reply = body.get("reply") if isinstance(body, dict) else None
    ok = status == 200 and isinstance(reply, str) and reply.strip() != "" and "{{" not in reply
    add("POST /reply returns clean text", ok,
        f"status={status} path={body.get('reply_path') if isinstance(body, dict) else '?'} "
        f"fallback={body.get('fallback_reason') if isinstance(body, dict) else '?'} reply={str(reply)[:80]!r}"
        + (f" detail={_detail(body)}" if _detail(body) else ""))

    status, _ = request(base, "GET", "/metrics")
    add("GET /metrics without token is 401", status == 401, f"status={status}")

    if ui:
        status, page = request(base, "GET", "/")
        add("GET / serves the UI", status == 200 and isinstance(page, str) and "app.js" in page, f"status={status}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--ui", action="store_true", help="also check that / serves public/index.html")
    ap.add_argument("--attempts", type=int, default=10, help="retries for /health while the service starts")
    ap.add_argument("--delay", type=float, default=3.0)
    ap.add_argument("--model-wait", type=float, default=0.0,
                    help="seconds to keep polling /health while it is up but has no model yet")
    a = ap.parse_args(argv)

    results = run(a.url, ui=a.ui, attempts=a.attempts, delay=a.delay, model_wait=a.model_wait)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in results)
    print(f"smoke test: {len(results) - failed}/{len(results)} passed against {a.url}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
