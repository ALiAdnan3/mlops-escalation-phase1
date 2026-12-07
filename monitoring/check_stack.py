"""End-to-end check of the running monitoring stack (docker compose up first). Owner: B.

    python monitoring/check_stack.py [--grafana-password ...] [--timeout 120]

1. Prometheus is ready and scrapes the service: up{job="escalation"} == 1 (bearer token accepted).
2. All alert rules from alerts.yml are loaded.
3. Grafana is healthy and serves the provisioned "Escalation service" dashboard.
4. An alert labelled action=retrain posted to Alertmanager is routed to the dispatcher (its log shows the
   dispatch, or "dry_run" without a token). Uses `docker compose logs`, so run it from the repo root.
Standard library only. Exit 0 pass, 1 fail.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

COMPOSE = ["docker", "compose", "-f", str(Path(__file__).with_name("docker-compose.yml"))]
EXPECTED_RULES = {"HighErrorRate", "HighLatencyP95", "DriftDetected", "ServiceDown", "MetricsStoreDown"}


def get_json(url: str, auth: tuple[str, str] | None = None, body: object | None = None, timeout: float = 10):
    headers = {"Accept": "application/json"}
    if auth:
        headers["Authorization"] = "Basic " + base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode()
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip() else {}


def wait_for(name: str, fn, timeout: float, every: float = 3.0):
    """Call fn until it returns a truthy value or the timeout passes. -> (ok, last value or error)"""
    deadline, last = time.time() + timeout, None
    while time.time() < deadline:
        try:
            last = fn()
            if last:
                return True, last
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(every)
    return False, last


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--alertmanager", default="http://localhost:9093")
    ap.add_argument("--grafana", default="http://localhost:3000")
    ap.add_argument("--grafana-user", default="admin")
    ap.add_argument("--grafana-password", default="admin")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--skip-dispatch", action="store_true")
    a = ap.parse_args(argv)
    results: list[tuple[str, bool, str]] = []

    def up():
        q = urllib.parse.quote('up{job="escalation"}')
        res = get_json(f"{a.prometheus}/api/v1/query?query={q}")["data"]["result"]
        return res and res[0]["value"][1] == "1" and res[0]
    ok, val = wait_for("scrape", up, a.timeout)
    if not ok:
        try:
            targets = get_json(f"{a.prometheus}/api/v1/targets")["data"]["activeTargets"]
            val = [(t.get("scrapeUrl"), t.get("health"), t.get("lastError")) for t in targets]
        except Exception:
            pass
    results.append(("Prometheus scrapes /metrics with the token (up == 1)", ok, str(val)[:300]))

    def rules():
        groups = get_json(f"{a.prometheus}/api/v1/rules")["data"]["groups"]
        names = {r["name"] for g in groups for r in g["rules"]}
        return EXPECTED_RULES <= names and names
    ok, val = wait_for("rules", rules, 30)
    results.append(("All alert rules loaded", ok, str(sorted(val)) if isinstance(val, set) else str(val)))

    auth = (a.grafana_user, a.grafana_password)
    ok, val = wait_for("grafana", lambda: get_json(f"{a.grafana}/api/health").get("database") == "ok", a.timeout)
    results.append(("Grafana healthy", ok, str(val)))

    def dash():
        d = get_json(f"{a.grafana}/api/dashboards/uid/escalation-service", auth=auth)
        return d["dashboard"]["title"] == "Escalation service" and len(d["dashboard"]["panels"])
    ok, val = wait_for("dashboard", dash, 60)
    results.append(("Dashboard provisioned", ok, f"{val} panels" if ok else str(val)))

    if not a.skip_dispatch:
        now = datetime.now(timezone.utc)
        alert = [{"labels": {"alertname": "DriftDetected", "action": "retrain", "severity": "page",
                             "source": "check_stack"},
                  "annotations": {"summary": "check_stack.py test alert"},
                  "startsAt": now.isoformat(), "endsAt": (now + timedelta(minutes=5)).isoformat()}]
        try:
            get_json(f"{a.alertmanager}/api/v2/alerts", body=alert)
            posted = True
        except Exception as e:
            posted, val = False, str(e)
        if posted:
            def dispatched():
                out = subprocess.run([*COMPOSE, "logs", "--no-color", "dispatcher"], capture_output=True,
                                     text=True, timeout=30).stdout
                hits = [ln for ln in out.splitlines() if '"action": "dry_run"' in ln or '"action": "dispatched"' in ln
                        or '"action": "cooldown"' in ln]
                return hits and hits[-1]
            ok, val = wait_for("dispatch", dispatched, 90, every=5)  # Alertmanager waits group_wait (30 s)
        else:
            ok = False
        results.append(("Alert routed Alertmanager -> dispatcher", ok, str(val)[:300]))

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in results)
    print(f"monitoring stack: {len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
