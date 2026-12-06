"""Eval gate CLI. Owner: C.

STUB: prints STUB, writes a stub report, exits 0. The real gate (task 4) scores the candidate head on
the fixed clean test split and fails (exit 1) on regression vs the benchmark.

    python -m src.gate --candidate <head.joblib> --benchmark benchmarks/production.json --out reports/gate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Eval gate (STUB)")
    p.add_argument("--candidate", required=True)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print("STUB gate: not implemented, NOT evaluating the candidate. Passing without checking anything.")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stub": True, "passed": None, "candidate": a.candidate,
                               "benchmark": a.benchmark}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
