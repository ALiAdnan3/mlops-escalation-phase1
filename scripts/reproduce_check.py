"""Did `dvc repro` reproduce the registered metrics? (work-division doc, C7)

Compares the freshly produced metrics with the versions committed in git (default: HEAD):
  same machine     every metric within 1e-3 (default; `make reproduce`)
  --cross-platform headline metrics (f1, pr_auc, intent_hit@k, mrr) within 0.01; other metrics are only
                   reported. Used by CI (Linux) and the Linux Docker image, because the committed numbers
                   come from a Windows laptop: different CPU math libraries change embeddings in the last
                   float digits, and the gradient-boosted trees bin features from the data, so a few
                   borderline cases flip. Measured: test F1 0.9810 (Windows) vs 0.9828 (Linux CI);
                   small per-rule groups move up to 0.01 (decision D59).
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


HEADLINE = {"f1", "pr_auc", "intent_hit_at_1", "intent_hit_at_5", "mrr"}


def compare(fresh: dict, ref: dict, tol: float, only: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Returns (problems, notes): problems fail the check, notes are differences outside `only`."""
    problems, notes = [], []
    for split in ("val", "test"):
        for k, v in ref.get(split, {}).items():
            got = fresh.get(split, {}).get(k)
            if got is None:
                problems.append(f"{split}.{k}: missing in the reproduced metrics")
            elif only is not None and k not in only:
                if abs(got - v) > 1e-3:
                    notes.append(f"{split}.{k}: reference {v} vs reproduced {got}")
            elif abs(got - v) > tol:
                problems.append(f"{split}.{k}: reference {v} vs reproduced {got}")
    return problems, notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--tol", type=float, default=None, help="default 1e-3, or 0.01 with --cross-platform")
    ap.add_argument("--cross-platform", action="store_true",
                    help="reference produced on another OS/CPU: check headline metrics with a wider tolerance")
    args = ap.parse_args()
    tol = args.tol if args.tol is not None else (0.01 if args.cross_platform else 1e-3)
    only = HEADLINE if args.cross_platform else None
    failed = False
    for fresh_path, ref_path in PAIRS:
        ref = committed(ref_path, args.rev, args.ref_dir)
        if ref is None:
            print(f"skip  {ref_path}: not committed at {args.rev} yet")
            continue
        problems, notes = compare(json.loads(Path(fresh_path).read_text(encoding="utf-8")), ref, tol, only)
        print(f"{'FAIL' if problems else 'ok  '}  {fresh_path} vs {args.rev}:{ref_path} (tolerance {tol})")
        for p in problems:
            print(f"      {p}")
        for n in notes:
            print(f"      note (not checked cross-platform): {n}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
