"""Production alias helpers for cd.yml, over the Vercel REST API (stdlib only). Owner: B.

    python scripts/vercel_prod.py current    [--host H] [--github-output]   # deployment serving production now
    python scripts/vercel_prod.py wait-alias --host H --deployment URL|ID   # until H points to that deployment
    python scripts/vercel_prod.py restore    --host H --to ID [--url URL]   # point H back to deployment ID

Why not the CLI: `vercel rollback` with a team-scoped token failed with "User not found (404)" (it looks up the
user), and `vercel deploy --prod` can return before the production alias moves, so a smoke test right after it
may hit the previous deployment. These calls only need project access.

Env: VERCEL_TOKEN (required), VERCEL_PROJECT_ID (required), VERCEL_ORG_ID (sent as teamId when it is a team id).
The token is only ever sent in the Authorization header; it is never printed.

Exit codes: 0 ok, 1 the operation failed (alias did not move, every restore strategy failed), 2 usage/config/API
access error.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

API = "https://api.vercel.com"


class VercelError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def host_of(url_or_host: str) -> str:
    """'https://x.vercel.app/path' or 'x.vercel.app' -> 'x.vercel.app'."""
    s = (url_or_host or "").strip()
    if "://" not in s:
        s = "https://" + s
    return (urllib.parse.urlparse(s).hostname or "").lower()


class Vercel:
    def __init__(self, token: str, project_id: str, org_id: str | None = None, opener: Callable | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        if not token or not project_id:
            raise VercelError("VERCEL_TOKEN and VERCEL_PROJECT_ID are required")
        self.token, self.project_id = token, project_id
        self.team_id = org_id if (org_id or "").startswith("team_") else None
        self._open = opener or urllib.request.urlopen
        self.sleep, self.clock = sleep, clock

    # ---- low level ---------------------------------------------------------------------------
    def request(self, method: str, path: str, query: dict | None = None, body: dict | None = None) -> dict:
        q = dict(query or {})
        if self.team_id:
            q["teamId"] = self.team_id
        url = f"{API}{path}" + (f"?{urllib.parse.urlencode(q)}" if q else "")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json", "User-Agent": "cd-vercel-prod"})
        try:
            with self._open(req, timeout=30) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise VercelError(f"{method} {path} -> HTTP {exc.code}: {_api_message(exc)}", exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VercelError(f"{method} {path} failed: {exc}") from None
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            raise VercelError(f"{method} {path}: response is not JSON") from None

    # ---- reads -------------------------------------------------------------------------------
    def deployment(self, id_or_url: str) -> dict:
        """{id, url} of a deployment given its id, its URL or its host."""
        key = id_or_url if id_or_url.startswith("dpl_") else host_of(id_or_url)
        d = self.request("GET", f"/v13/deployments/{urllib.parse.quote(key)}")
        return {"id": d.get("id") or d.get("uid"), "url": _https(d.get("url"))}

    def alias_target(self, host: str) -> str | None:
        """Deployment id the alias `host` points to now (None when the alias has no deployment)."""
        a = self.request("GET", f"/v4/aliases/{urllib.parse.quote(host_of(host))}",
                         {"projectId": self.project_id})
        return a.get("deploymentId")

    def current(self, host: str | None = None) -> dict:
        """The deployment production serves: the alias target of `host`, or else the newest READY production
        deployment of the project."""
        if host:
            dep_id = self.alias_target(host)
            if dep_id:
                return {**self.deployment(dep_id), "source": f"alias {host_of(host)}"}
        r = self.request("GET", "/v6/deployments",
                         {"projectId": self.project_id, "target": "production", "state": "READY", "limit": 1})
        deps = r.get("deployments") or []
        if not deps:
            raise VercelError("the project has no READY production deployment")
        d = deps[0]
        return {"id": d.get("uid") or d.get("id"), "url": _https(d.get("url")), "source": "latest production"}

    def wait_alias(self, host: str, deployment_id: str, timeout: float = 180, every: float = 5) -> bool:
        end = self.clock() + timeout
        while True:
            try:
                if self.alias_target(host) == deployment_id:
                    return True
            except VercelError as exc:
                log(f"alias lookup failed, retrying: {exc}")
            if self.clock() >= end:
                return False
            self.sleep(every)

    # ---- writes ------------------------------------------------------------------------------
    def promote(self, deployment_id: str) -> None:
        """Point all production domains to an existing deployment (no rebuild)."""
        self.request("POST", f"/v10/projects/{urllib.parse.quote(self.project_id)}/promote/"
                             f"{urllib.parse.quote(deployment_id)}")

    def assign_alias(self, deployment_id: str, host: str) -> None:
        self.request("POST", f"/v2/deployments/{urllib.parse.quote(deployment_id)}/aliases",
                     body={"alias": host_of(host)})


def _https(url: str | None) -> str | None:
    if not url:
        return None
    return url if "://" in url else f"https://{url}"


def _api_message(exc: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(exc.read() or b"{}")
        err = body.get("error") or {}
        return f"{err.get('code', '')} {err.get('message', '')}".strip() or exc.reason
    except Exception:  # noqa: BLE001
        return str(exc.reason)


def log(msg: str) -> None:
    print(msg, flush=True)


def restore(v: Vercel, host: str, to_id: str, to_url: str | None = None, run: Callable | None = None,
            verify_timeout: float = 60) -> str | None:
    """Point `host` back to deployment `to_id`. Strategies in order, each verified by reading the alias:
    REST promote, `vercel rollback <url>`, REST alias assignment. -> name of the strategy that worked, or None."""
    run = run or subprocess.run
    org = os.environ.get("VERCEL_ORG_ID", "")

    def cli_rollback():
        target = to_url or to_id
        cmd = ["vercel", "rollback", target, f"--token={v.token}", "--timeout=60s"]
        if org:
            cmd.append(f"--scope={org}")
        r = run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise VercelError(f"vercel rollback exited {r.returncode}: {tail[0].replace(v.token, '***')}")

    strategies = [("rest-promote", lambda: v.promote(to_id)), ("cli-rollback", cli_rollback),
                  ("rest-alias", lambda: v.assign_alias(to_id, host))]
    for name, fn in strategies:
        try:
            fn()
        except (VercelError, OSError, subprocess.SubprocessError) as exc:
            log(f"restore via {name}: failed ({exc})")
            continue
        if v.wait_alias(host, to_id, timeout=verify_timeout):
            log(f"restore via {name}: {host_of(host)} now serves {to_id}")
            return name
        log(f"restore via {name}: accepted, but {host_of(host)} does not point to {to_id} yet")
    return None


def _github_output(pairs: dict) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        for k, val in pairs.items():
            f.write(f"{k}={val}\n")


def main(argv: list[str] | None = None, opener=None, run=None, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("current")
    c.add_argument("--host", default=os.environ.get("APP_URL") or None)
    c.add_argument("--github-output", action="store_true", help="also write id= and url= to $GITHUB_OUTPUT")
    w = sub.add_parser("wait-alias")
    w.add_argument("--host", required=True)
    w.add_argument("--deployment", required=True, help="new deployment URL or id")
    w.add_argument("--timeout", type=float, default=180)
    w.add_argument("--every", type=float, default=5)
    r = sub.add_parser("restore")
    r.add_argument("--host", required=True)
    r.add_argument("--to", required=True, help="deployment id to restore")
    r.add_argument("--url", default=None, help="its URL (for the CLI fallback)")
    r.add_argument("--verify-timeout", type=float, default=60)
    a = ap.parse_args(argv)

    try:
        v = Vercel(os.environ.get("VERCEL_TOKEN", ""), os.environ.get("VERCEL_PROJECT_ID", ""),
                   os.environ.get("VERCEL_ORG_ID"), opener=opener, sleep=sleep)
        if a.cmd == "current":
            d = v.current(a.host)
            log(f"production: {d['id']} {d['url']} ({d['source']})")
            if a.github_output:
                _github_output({"id": d["id"], "url": d["url"] or ""})
            return 0
        if a.cmd == "wait-alias":
            new = v.deployment(a.deployment)
            log(f"waiting for {host_of(a.host)} -> {new['id']} (up to {a.timeout:.0f} s)")
            if v.wait_alias(a.host, new["id"], a.timeout, a.every):
                log(f"{host_of(a.host)} serves the new deployment {new['id']}")
                return 0
            log(f"::error::{host_of(a.host)} still does not point to {new['id']} after {a.timeout:.0f} s; "
                "the smoke test would test the previous deployment")
            return 1
        name = restore(v, a.host, a.to, a.url, run=run, verify_timeout=a.verify_timeout)
        if name:
            return 0
        log(f"::error::Automatic rollback failed. Roll back by hand: Vercel dashboard > the project > "
            f"Deployments > deployment {a.to} > ... > Instant Rollback (or Promote to Production).")
        return 1
    except VercelError as exc:
        log(f"::error::vercel_prod {a.cmd}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
