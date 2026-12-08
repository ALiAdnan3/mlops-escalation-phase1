"""Alertmanager webhook -> GitHub repository_dispatch (starts retrain.yml). Owner: B.

Alertmanager's webhook body has a fixed format, and GitHub's dispatch API needs {"event_type": ...} plus a
token, so this small relay sits between them. Standard library only; runs in the compose stack.

    POST /alert   Alertmanager webhook. Firing alerts labelled action=retrain trigger one dispatch
                  (event_type "drift-alert"), then nothing more for DISPATCH_COOLDOWN_S seconds.
    GET  /health  200

Env: GITHUB_REPOSITORY (owner/repo), GH_DISPATCH_PAT (fine-grained token with Contents: read and write on
this repo only; empty = dry run, logs what it would send), DISPATCH_COOLDOWN_S (default 3600), PORT (8080).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EVENT_TYPE = "drift-alert"
API = "https://api.github.com"


def retrain_alerts(payload: dict) -> list[dict]:
    """Firing alerts that ask for a retrain."""
    alerts = payload.get("alerts") if isinstance(payload, dict) else None
    if not isinstance(alerts, list):
        return []
    return [a for a in alerts if isinstance(a, dict) and a.get("status") == "firing"
            and (a.get("labels") or {}).get("action") == "retrain"]


def dispatch_body(alerts: list[dict]) -> dict:
    first = alerts[0]
    return {
        "event_type": EVENT_TYPE,
        "client_payload": {
            "alertname": first.get("labels", {}).get("alertname", ""),
            "starts_at": first.get("startsAt", ""),
            "summary": first.get("annotations", {}).get("summary", ""),
            "n_alerts": len(alerts),
        },
    }


def send(repo: str, token: str, body: dict, timeout: float = 10.0) -> int:
    req = urllib.request.Request(
        f"{API}/repos/{repo}/dispatches", data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json",
                 "User-Agent": "escalation-alert-dispatcher"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


class Dispatcher:
    def __init__(self, repo: str, token: str, cooldown_s: float, sender=send, clock=time.time):
        self.repo, self.token, self.cooldown_s = repo, token, cooldown_s
        self.sender, self.clock = sender, clock
        self.last_sent: float | None = None
        self.lock = threading.Lock()

    def handle(self, payload: dict) -> dict:
        """-> {"action": "ignored"|"cooldown"|"dry_run"|"dispatched"|"error", ...}"""
        alerts = retrain_alerts(payload)
        if not alerts:
            return {"action": "ignored"}
        with self.lock:
            now = self.clock()
            if self.last_sent is not None and now - self.last_sent < self.cooldown_s:
                return {"action": "cooldown", "retry_in_s": round(self.cooldown_s - (now - self.last_sent))}
            body = dispatch_body(alerts)
            if not self.token:
                self.last_sent = now
                return {"action": "dry_run", "would_send": body}
            status = self.sender(self.repo, self.token, body)
            if status == 204:
                self.last_sent = now
                return {"action": "dispatched", "status": status, "event_type": EVENT_TYPE}
            return {"action": "error", "status": status}


def make_handler(d: Dispatcher):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            self._reply(200 if self.path == "/health" else 404, {"ok": self.path == "/health"})

        def do_POST(self):  # noqa: N802
            if self.path != "/alert":
                return self._reply(404, {"ok": False})
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 1_000_000)
                payload = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, OSError):
                return self._reply(400, {"ok": False, "error": "bad json"})
            result = d.handle(payload)
            print(json.dumps({"ts": int(time.time()), **result}), flush=True)
            self._reply(200, result)

        def log_message(self, *args):  # quiet: results are logged as JSON above
            pass

    return Handler


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_DISPATCH_PAT", "")
    if not repo:
        print("GITHUB_REPOSITORY is required", file=sys.stderr)
        return 2
    d = Dispatcher(repo, token, float(os.environ.get("DISPATCH_COOLDOWN_S", "3600")))
    port = int(os.environ.get("PORT", "8080"))
    print(f"dispatcher: repo={repo} mode={'live' if token else 'DRY RUN (no GH_DISPATCH_PAT)'} "
          f"cooldown={d.cooldown_s:.0f}s port={port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(d)).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
