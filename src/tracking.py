"""Shared MLflow + provenance helpers (baseline, train, evaluate, register all log the same way).

Tracking target:
  1. MLFLOW_TRACKING_URI if set (e.g. sqlite:///mlflow.db to force local runs);
  2. DagsHub when a username + token are available (env or .env);
  3. otherwise local sqlite:///mlflow.db, so graders can run `dvc repro` without an account.
sqlite rather than ./mlruns because the file store has no model-registry aliases and is being phased out.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

LOCAL_TRACKING_URI = "sqlite:///mlflow.db"


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); never overrides variables already set."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() and v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def resolve_tracking_uri(dagshub_uri: str) -> str:
    load_dotenv()
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    user = os.environ.get("MLFLOW_TRACKING_USERNAME") or os.environ.get("DAGSHUB_USERNAME")
    # DAGSHUB_USER_TOKEN is the name used in the work-division doc; DAGSHUB_TOKEN is what B shipped
    token = (os.environ.get("MLFLOW_TRACKING_PASSWORD") or os.environ.get("DAGSHUB_TOKEN")
             or os.environ.get("DAGSHUB_USER_TOKEN"))
    if user and token:
        os.environ["MLFLOW_TRACKING_USERNAME"], os.environ["MLFLOW_TRACKING_PASSWORD"] = user, token
        return dagshub_uri
    print(f"mlflow: no DagsHub credentials found -> logging to local {LOCAL_TRACKING_URI} "
          "(fine for graders; team runs must go to DagsHub)", file=sys.stderr)
    return LOCAL_TRACKING_URI


def setup_mlflow(tracking_uri: str, experiment: str) -> str:
    """Point mlflow at the resolved store and experiment; returns the URI actually used."""
    import mlflow

    uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return uri


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def data_version(paths: list[Path]) -> str:
    """Hash of the processed files' md5s (the same md5s dvc.lock records)."""
    joined = "".join(f"{p.name}:{file_md5(p)};" for p in sorted(paths))
    return hashlib.md5(joined.encode()).hexdigest()[:12]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def flatten(d: dict, prefix: str = "") -> dict[str, str]:
    """Nested params -> {"a.b": "value"}; MLflow caps param values, so long ones are truncated."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = str(v)[:500]
    return out
