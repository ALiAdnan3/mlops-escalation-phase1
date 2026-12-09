"""Promote the challenger to production if it beats the champion on drifted data without losing clean quality. Owner: C.

    python -m src.promote --out reports/promotion.json
    python -m src.promote --out reports/promotion.json --dry-run     # verdict only, change nothing

Both heads are downloaded from the registry and scored with their own thresholds on the clean test split and
on the drifted copy of it (data/drift/test_drift.parquet), through the training-path encoder. Rule (params.yaml
`promote`), all three required:
  clean F1          >= champion - max_f1_drop (0.005)
  clean recall_R2   >= champion - max_recall_r2_drop (0.01)
  drifted F1        >= champion + min_drift_f1_gain (0.01)
Pass: challenger -> stage Production + alias `champion`, old champion -> Archived (the version src.rollback
restores), Redis `champion` written, so the service switches without a redeploy.
Fail: production untouched; challenger tagged `rejected` and archived. The report is written either way.

Exit 0 promoted, 1 rejected, 2 error. Needs `dvc pull`, the training stack, DagsHub and Upstash credentials
(--dry-run needs no Upstash).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.modeling import score_split
from src.register import alias_version
from src.retrain import HEAD_FILE
from src.rollback import SKIP_TAGS, UpstashREST, champion_record


class PromoteError(Exception):
    pass


def decide(champion: dict, challenger: dict, rule: dict) -> list[dict]:
    """The three promotion checks on {"clean": metrics, "drift": metrics} of both models."""
    wanted = (("clean", "f1", -float(rule["max_f1_drop"])),
              ("clean", "recall_R2", -float(rule["max_recall_r2_drop"])),
              ("drift", "f1", float(rule["min_drift_f1_gain"])))
    out = []
    for split, metric, margin in wanted:
        if metric not in champion[split] or metric not in challenger[split]:
            raise PromoteError(f"{split} {metric} cannot be compared")
        ref, value = float(champion[split][metric]), float(challenger[split][metric])
        out.append({"check": f"{split}_{metric}", "champion": round(ref, 6), "challenger": round(value, 6),
                    "minimum": round(ref + margin, 6), "passed": bool(value >= ref + margin - 1e-9)})
    return out


def download_head(name: str, version: str):
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{version}", dst_path=tmp))
        found = sorted(root.rglob(HEAD_FILE))
        if not found:
            raise PromoteError(f"v{version} has no {HEAD_FILE}")
        return joblib.load(found[0])


def evaluate(models: dict, clean: pd.DataFrame, drift: pd.DataFrame, clean_emb, embed=None) -> dict:
    """{role: head} -> {role: {"clean": metrics, "drift": metrics}}.

    `clean_emb(head)` returns the cached test embeddings of that head's encoder; the drifted queries are
    encoded once per distinct encoder with `embed(head, queries)` (default: the head's own)."""
    embed = embed or (lambda head, queries: head._embed(queries))
    drift_queries, cache, out = drift["query"].astype(str).tolist(), {}, {}
    for role, head in models.items():
        key = json.dumps(head.embed, sort_keys=True)
        if key not in cache:
            cache[key] = (clean_emb(head), embed(head, drift_queries))
        splits = {}
        for split, df, emb in (("clean", clean, cache[key][0]), ("drift", drift, cache[key][1])):
            proba = head.predict_proba(df["query"].astype(str).tolist(), emb)[:, 1]
            splits[split] = {k: round(float(v), 6) for k, v in score_split(df, proba, head.threshold).items()}
        out[role] = splits
    return out


def read_versions(client, name: str, redis=None):
    """-> (champion version object, challenger version object, raw Redis `champion` or None)."""
    champ_v, chall_v = alias_version(client, name, "champion"), alias_version(client, name, "challenger")
    if champ_v is None:
        raise PromoteError(f"{name} has no `champion` alias")
    if chall_v is None:
        raise PromoteError(f"{name} has no `challenger` alias; run src.retrain first")
    if champ_v == chall_v:
        raise PromoteError(f"v{champ_v} is both champion and challenger")
    champ, chall = client.get_model_version(name, champ_v), client.get_model_version(name, chall_v)
    marked = [t for t in SKIP_TAGS if t in (chall.tags or {})]
    if marked:
        raise PromoteError(f"challenger v{chall_v} is tagged {marked}")
    raw = redis.get("champion") if redis is not None else None
    if raw:
        live = str(json.loads(raw).get("version"))
        if live != champ_v:                       # comparing against a model that is not serving would mislead
            raise PromoteError(f"Redis serves v{live} but the registry champion is v{champ_v}; make them agree first")
    return champ, chall, raw


def apply_promotion(client, redis, name: str, champ, chall, previous_raw: str | None) -> dict:
    """Registry first, then Redis; if the Redis write fails the registry is put back. -> the new record."""
    old, new = str(champ.version), str(chall.version)
    record = champion_record(name, chall)
    client.transition_model_version_stage(name, new, stage="Production")
    client.set_registered_model_alias(name, "champion", new)
    client.transition_model_version_stage(name, old, stage="Archived")
    try:
        redis.set("champion", json.dumps(record))
        if str(json.loads(redis.get("champion"))["version"]) != new:
            raise PromoteError("Redis `champion` did not change")
    except Exception as exc:
        client.transition_model_version_stage(name, old, stage="Production")
        client.set_registered_model_alias(name, "champion", old)
        client.transition_model_version_stage(name, new, stage="Staging")
        if previous_raw:
            try:
                redis.set("champion", previous_raw)     # in case the failed write had landed
            except Exception:  # noqa: BLE001 - Redis is down; the original error is reported below
                pass
        raise PromoteError(f"Redis update failed, registry restored to v{old}: {exc}") from exc
    client.delete_registered_model_alias(name, "challenger")
    return record


def apply_rejection(client, name: str, chall, reason: str) -> None:
    version = str(chall.version)
    client.set_model_version_tag(name, version, "rejected", reason[:500])
    client.transition_model_version_stage(name, version, stage="Archived")
    client.delete_registered_model_alias(name, "challenger")


def promote(client, redis, name: str, rule: dict, clean, drift, clean_emb, embed=None, load=download_head,
            dry_run: bool = False) -> dict:
    """-> report with "status": "promoted" | "rejected" and "dry_run"; raises on anything else."""
    if redis is None and not dry_run:
        raise PromoteError("a Redis client is required to promote")
    champ, chall, raw = read_versions(client, name, redis)
    models = {"champion": load(name, str(champ.version)), "challenger": load(name, str(chall.version))}
    metrics = evaluate(models, clean, drift, clean_emb, embed)
    checks = decide(metrics["champion"], metrics["challenger"], rule)
    passed = all(c["passed"] for c in checks)
    report = {"status": "promoted" if passed else "rejected", "dry_run": dry_run,
              "champion_version": str(champ.version), "challenger_version": str(chall.version), "checks": checks,
              "thresholds": {r: round(float(m.threshold), 6) for r, m in models.items()}, "metrics": metrics,
              "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if dry_run:
        return report
    if passed:
        report["champion"] = apply_promotion(client, redis, name, champ, chall, raw)
    else:
        failed = ", ".join(f"{c['check']} {c['challenger']} < {c['minimum']}" for c in checks if not c["passed"])
        apply_rejection(client, name, chall, failed)
    return report


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--drift-test", default=None, help="default: params promote.drift_test")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        from src.baseline import resolve_tracking_uri
        from src.gate import _cached_embeddings

        params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
        cfg, rule = params["train"], params["promote"]
        clean_path = Path(params["features"]["splits_dir"]) / "test.parquet"
        drift_path = Path(a.drift_test or rule["drift_test"])
        clean, drift = pd.read_parquet(clean_path), pd.read_parquet(drift_path)
        mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))   # also loads .env
        url, token = os.environ.get("UPSTASH_REDIS_REST_URL"), os.environ.get("UPSTASH_REDIS_REST_TOKEN")
        redis = UpstashREST(url, token) if url and token else None
        if redis is None and not a.dry_run:
            raise PromoteError("UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN must be set")
        report = promote(MlflowClient(), redis, cfg["registered_model"], rule, clean, drift,
                         clean_emb=lambda head: np.asarray(_cached_embeddings(head, params, len(clean))),
                         dry_run=a.dry_run)
        report["data"] = {"clean": clean_path.as_posix(), "drift": drift_path.as_posix()}
        code = 0 if report["status"] == "promoted" else 1
    except Exception as exc:  # noqa: BLE001 - an uncaught exception would exit 1, which means "rejected"
        report = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        code = 2

    _write(Path(a.out), report)
    if code == 2:
        print(f"promote: ERROR {report['error']}", file=sys.stderr)
        return code
    for c in report["checks"]:
        print(f"[{'ok' if c['passed'] else 'FAIL'}] {c['check']} challenger {c['challenger']:.6f} "
              f"(champion {c['champion']:.6f}, minimum {c['minimum']:.6f})")
    verdict = f"v{report['challenger_version']} {report['status'].upper()} (champion was v{report['champion_version']})"
    print(f"promote: {verdict}{' [dry run, nothing changed]' if a.dry_run else ''} -> {a.out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
