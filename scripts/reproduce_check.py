"""Did `dvc repro` reproduce the registered metrics? (work-division doc, C7)

Compares the freshly produced metrics with the versions committed in git (default: HEAD), within an
absolute tolerance of 1e-3 (CPU float differences across machines are why it isn't exact equality):
  reports/candidate_metrics.json  val + test   vs  committed reports/registered_metrics.json
  reports/baseline_metrics.json   val + test   vs  committed reports/baseline_metrics.json
Exit code 1 on any mismatch. Usage: python scripts/reproduce_check.py [--rev HEAD | --ref-dir DIR] [--tol 1e-3]
--ref-dir reads the reference files from a directory instead of git (the reproduce Docker image has no .git).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PAIRS = [("reports/candidate_metrics.json", "reports/registered_metrics.json"),
         ("reports/baseline_metrics.json", "reports/baseline_metrics.json")]


def committed(path: str, rev: str, ref_dir: str | None = None) -> dict | None:
    if ref_dir:
        p = Path(ref_dir) / Path(path).name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    try:
        out = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError:
        return None
    return json.loads(out)


def compare(fresh: dict, ref: dict, tol: float) -> list[str]:
    problems = []
    for split in ("val", "test"):
        for k, v in ref.get(split, {}).items():
            got = fresh.get(split, {}).get(k)
            if got is None or abs(got - v) > tol:
                problems.append(f"{split}.{k}: reference {v} vs reproduced {got}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    failed = False
    for fresh_path, ref_path in PAIRS:
        ref = committed(ref_path, args.rev, args.ref_dir)
        if ref is None:
            print(f"skip  {ref_path}: not committed at {args.rev} yet")
            continue
        problems = compare(json.loads(Path(fresh_path).read_text(encoding="utf-8")), ref, args.tol)
        print(f"{'FAIL' if problems else 'ok  '}  {fresh_path} vs {args.rev}:{ref_path}")
        for p in problems:
            print(f"      {p}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
