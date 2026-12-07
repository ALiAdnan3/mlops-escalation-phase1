"""Freeze the production benchmark (Member C).

    python -m src.benchmark        # reports/registered_metrics.json + reports/registry.json -> benchmarks/production.json

Run after `dvc repro` and commit the output. The CI gate (src/gate.py) compares a candidate with it.
Exit codes: 0 written, 2 inputs missing or inconsistent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ("f1", "precision", "recall", "pr_auc", "recall_R1", "recall_R2", "recall_R3")
# Gate fails if candidate < benchmark - tolerance (docs: Phase 2 plan, P5)
TOLERANCES = {"f1": 0.005, "recall_R2": 0.01, "pr_auc": 0.005}


def build_benchmark(metrics: dict, registry: dict) -> dict:
    if str(metrics["run_id"]) != str(registry["run_id"]):
        raise ValueError(f"metrics run {metrics['run_id']} != registry run {registry['run_id']}; "
                         "run `dvc repro` first")
    return {
        "schema": 1,
        "registered_model": registry["registered_model"],
        "version": str(registry["version"]),
        "run_id": metrics["run_id"],
        "run_name": metrics["run_name"],
        "data_version": metrics["data_version"],
        "threshold": metrics["threshold"],
        "val": {k: metrics["val"][k] for k in METRICS},
        "test": {k: metrics["test"][k] for k in METRICS},
        "tolerances": dict(TOLERANCES),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default="reports/registered_metrics.json")
    ap.add_argument("--registry", default="reports/registry.json")
    ap.add_argument("--out", default="benchmarks/production.json")
    a = ap.parse_args(argv)
    try:
        bench = build_benchmark(json.loads(Path(a.metrics).read_text(encoding="utf-8")),
                                json.loads(Path(a.registry).read_text(encoding="utf-8")))
    except (OSError, KeyError, ValueError) as exc:
        print(f"benchmark: {exc!r}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"benchmark: {out} <- {bench['registered_model']} v{bench['version']} ({bench['run_name']}), "
          f"test f1 {bench['test']['f1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
