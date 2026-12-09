"""Roll production back to the previous model version: registry + Redis `champion`. Owner: B.

    python -m src.rollback --out reports/rollback.json                 # back to the previous champion
    python -m src.rollback --to-version 3 --out reports/rollback.json  # to a specific version
    python -m src.rollback --dry-run                                   # show the plan, change nothing

The service reads the Redis key `champion` on each request and loads that version's head from the
registry when it changes, so production is back on the old head on the next request, without a redeploy.

Steps (registry convention: alias `champion` = stage Production, old versions Archived):
  1. current = version behind alias `champion` (or the Production version if aliases are unsupported);
  2. target = --to-version, else the most recently archived version that is not tagged `rejected` or
     `rolled_back` and is not the current one;
  3. registry: target -> Production + alias `champion`; current -> Archived + tags `rolled_back`,
     `rollback_reason`;
  4. Redis: `champion` = {"version", "run_id", "artifact_uri", "updated_at"} (docs/contracts.md section 3).
Exit 0 rolled back (or dry run), 1 nothing to roll back to, 2 error.

Env: DAGSHUB_USERNAME + DAGSHUB_TOKEN (MLflow registry), UPSTASH_REDIS_REST_URL + UPSTASH_REDIS_REST_TOKEN.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

SKIP_TAGS = ("rejected", "rolled_back")


class UpstashREST:
    """Minimal Upstash Redis REST client (GET/SET), standard library only."""

    def __init__(self, url: str, token: str, timeout: float = 10.0):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def _cmd(self, *args):
        req = urllib.request.Request(self.url, data=json.dumps(list(args)).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(f"upstash: {out['error']}")
        return out.get("result")

    def get(self, key: str):
        return self._cmd("GET", key)

    def set(self, key: str, value: str):
        return self._cmd("SET", key, value)


def _tags(v) -> dict:
    return dict(getattr(v, "tags", None) or {})


def current_champion(client, name: str):
    """The champion version object: alias first, else the newest Production version, else None."""
    try:
        return client.get_model_version_by_alias(name, "champion")
    except Exception:  # noqa: BLE001 - alias missing or not supported by the server
        prod = [v for v in client.search_model_versions(f"name='{name}'") if v.current_stage == "Production"]
        return max(prod, key=lambda v: int(v.version)) if prod else None


def pick_target(versions: list, current_version: str | None, to_version: str | None = None):
    """The version to roll back to, or None."""
    by_v = {str(v.version): v for v in versions}
    if to_version is not None:
        return by_v.get(str(to_version))
    candidates = [v for v in versions
                  if str(v.version) != str(current_version) and v.current_stage == "Archived"
                  and not any(t in _tags(v) for t in SKIP_TAGS)]
    if not candidates:
        return None
    return max(candidates, key=lambda v: (int(getattr(v, "last_updated_timestamp", 0) or 0), int(v.version)))


def champion_record(name: str, version) -> dict:
    return {"version": str(version.version), "run_id": getattr(version, "run_id", "") or "",
            "artifact_uri": f"models:/{name}/{version.version}",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def rollback(client, redis, name: str, to_version: str | None = None, reason: str = "",
             dry_run: bool = False, tag_previous: bool = True) -> dict:
    """-> report dict with "status": "rolled_back" | "dry_run" | "nothing_to_roll_back".

    tag_previous=False (the drill's forced promotion) archives the replaced champion without the
    `rolled_back` tag, so it stays the target of the real rollback that follows."""
    cur = current_champion(client, name)
    cur_v = str(cur.version) if cur is not None else None
    versions = list(client.search_model_versions(f"name='{name}'"))
    target = pick_target(versions, cur_v, to_version)
    report = {"registered_model": name, "from_version": cur_v,
              "to_version": str(target.version) if target is not None else None,
              "reason": reason, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if target is None or str(target.version) == cur_v:
        why = f"version {to_version} not found" if to_version and target is None else "no previous version"
        return {**report, "status": "nothing_to_roll_back", "detail": why if target is None else "already champion"}
    record = champion_record(name, target)
    report["champion"] = record
    if dry_run:
        return {**report, "status": "dry_run"}

    tv = str(target.version)
    client.transition_model_version_stage(name, tv, stage="Production", archive_existing_versions=False)
    try:
        client.set_registered_model_alias(name, "champion", tv)
        report["alias_set"] = True
    except Exception as exc:  # noqa: BLE001 - stage is the fallback convention
        report["alias_set"] = False
        report["alias_error"] = str(exc)[:200]
    if cur_v is not None:
        client.transition_model_version_stage(name, cur_v, stage="Archived")
    if cur_v is not None and tag_previous:
        client.set_model_version_tag(name, cur_v, "rolled_back", report["at"])
        if reason:
            client.set_model_version_tag(name, cur_v, "rollback_reason", reason[:500])
    redis.set("champion", json.dumps(record))
    report["redis_champion"] = json.loads(redis.get("champion"))
    return {**report, "status": "rolled_back"}


def _clients():
    import mlflow
    from mlflow.tracking import MlflowClient

    from src.baseline import resolve_tracking_uri

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    cfg = params["train"]
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))
    url, token = os.environ.get("UPSTASH_REDIS_REST_URL"), os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if not url or not token:
        raise RuntimeError("UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN must be set")
    return MlflowClient(), UpstashREST(url, token), cfg["registered_model"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--to-version", default=None)
    ap.add_argument("--reason", default="canary failed after promotion")
    ap.add_argument("--out", default="reports/rollback.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-tag-previous", action="store_true",
                    help="drill only: archive the replaced champion without tagging it rolled_back")
    a = ap.parse_args(argv)
    try:
        client, redis, name = _clients()
        report = rollback(client, redis, name, a.to_version, a.reason, a.dry_run, not a.no_tag_previous)
    except Exception as exc:  # noqa: BLE001 - registry or Redis unreachable
        print(f"rollback: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    msg = {"rolled_back": f"production v{report['from_version']} -> v{report['to_version']}",
           "dry_run": f"would roll back v{report['from_version']} -> v{report['to_version']}",
           "nothing_to_roll_back": f"nothing to roll back to ({report.get('detail')})"}[report["status"]]
    print(f"rollback: {msg}; report -> {out}")
    return 1 if report["status"] == "nothing_to_roll_back" else 0


if __name__ == "__main__":
    sys.exit(main())
