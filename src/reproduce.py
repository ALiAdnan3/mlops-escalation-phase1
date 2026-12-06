"""One-command reproduction check (Member C).

    python -m src.reproduce                 # run `dvc repro`, then compare metrics with the committed ones
    python -m src.reproduce --force         # re-run every stage even if DVC thinks it is up to date
    python -m src.reproduce --stage train   # only reproduce one stage (and what it depends on)
    python -m src.reproduce --check-only    # no pipeline run: compare current file with the committed one

What is compared
  Expected = reports/registered_metrics.json as COMMITTED (`git show HEAD:<path>`; falls back to the
  file on disk when git is unavailable). It is read BEFORE the pipeline runs, because the pipeline
  overwrites it.  Actual = the file after the run.
  Every numeric value must agree within --tolerance (absolute, default 1e-2: container embeddings differ
  in the last float bits). Keys named in IGNORE_KEYS (threshold, run_id, data_version) are not compared:
  the threshold is a plateau centre, the others change on every run. Other text values (run name) that
  differ are reported as warnings, not failures.

Exit codes: 0 metrics reproduced, 1 metrics differ, 2 pipeline failed or a file is missing.

MLflow: with no DagsHub credentials the pipeline logs to a local sqlite file (what a grader gets);
with DAGSHUB_USERNAME + DAGSHUB_TOKEN set it logs to DagsHub, so --force there adds new runs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

DEFAULT_METRICS = "reports/registered_metrics.json"
IGNORE_KEYS = ("threshold", "run_id", "data_version")   # matched on the last part of the key


def flatten(obj, prefix: str = "") -> dict:
    """{'val': {'f1': 0.9}} -> {'val.f1': 0.9}"""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = obj
    return out


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(expected: dict, actual: dict, tol: float,
            ignore: tuple[str, ...] = IGNORE_KEYS) -> tuple[list[tuple], list[str]]:
    """Returns (rows, warnings). rows = (key, expected, actual, abs_diff, ok) for numeric keys.
    Keys whose last part is in `ignore` are skipped entirely."""
    e = {k: v for k, v in flatten(expected).items() if k.split(".")[-1] not in ignore}
    a = {k: v for k, v in flatten(actual).items() if k.split(".")[-1] not in ignore}
    rows, warnings = [], []
    for key in sorted(set(e) | set(a)):
        if key not in a:
            rows.append((key, e[key], None, None, False))
        elif key not in e:
            rows.append((key, None, a[key], None, False))
        elif _is_num(e[key]) and _is_num(a[key]):
            if math.isnan(e[key]) and math.isnan(a[key]):
                diff = 0.0
            else:
                diff = abs(e[key] - a[key])
            rows.append((key, e[key], a[key], diff, diff <= tol))
        elif e[key] != a[key]:
            warnings.append(f"{key}: expected {e[key]!r}, got {a[key]!r}")
    return rows, warnings


def load_expected(path: str) -> tuple[dict, str]:
    """Committed version if git can supply it, else the file on disk."""
    try:
        text = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, text=True,
                              check=True).stdout
        return json.loads(text), "git HEAD"
    except Exception:  # noqa: BLE001 - no git, not a repo, or file not committed yet
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"{path} not found in git HEAD or on disk") from None
        return json.loads(p.read_text(encoding="utf-8")), "working copy"


def run_pipeline(force: bool, stage: str | None) -> int:
    cmd = [sys.executable, "-m", "dvc", "repro"]
    if force:
        cmd.append("--force")
    if stage:
        cmd += ["--single-item", stage]
    print("reproduce: " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=DEFAULT_METRICS, help="metrics file written by the pipeline")
    ap.add_argument("--tolerance", type=float, default=1e-2, help="absolute tolerance on numeric values")
    ap.add_argument("--ignore", nargs="*", default=list(IGNORE_KEYS), help="key names not compared")
    ap.add_argument("--force", action="store_true", help="dvc repro --force (re-run all stages)")
    ap.add_argument("--stage", help="reproduce only this stage (dvc repro --single-item)")
    ap.add_argument("--check-only", action="store_true", help="skip the pipeline, only compare")
    args = ap.parse_args(argv)

    try:
        expected, source = load_expected(args.metrics)
    except FileNotFoundError as exc:
        print(f"reproduce: {exc}", file=sys.stderr)
        return 2
    print(f"reproduce: expected metrics from {source} ({args.metrics})")

    if not args.check_only:
        rc = run_pipeline(args.force, args.stage)
        if rc != 0:
            print(f"reproduce: dvc repro failed with exit code {rc}", file=sys.stderr)
            return 2

    path = Path(args.metrics)
    if not path.exists():
        print(f"reproduce: pipeline did not produce {args.metrics}", file=sys.stderr)
        return 2
    actual = json.loads(path.read_text(encoding="utf-8"))

    rows, warnings = compare(expected, actual, args.tolerance, tuple(args.ignore))
    print(f"reproduce: tolerance {args.tolerance:g}, ignoring {', '.join(args.ignore) or 'nothing'}")
    width = max((len(r[0]) for r in rows), default=10)
    print(f"\n{'metric':<{width}}  {'expected':>10}  {'actual':>10}  {'abs diff':>9}  status")
    for key, e, a, diff, ok in rows:
        fe = "-" if e is None else f"{e:.6f}"
        fa = "-" if a is None else f"{a:.6f}"
        fd = "-" if diff is None else f"{diff:.2e}"
        print(f"{key:<{width}}  {fe:>10}  {fa:>10}  {fd:>9}  {'ok' if ok else 'MISMATCH'}")
    for w in warnings:
        print(f"warning (text value differs): {w}")

    bad = [r for r in rows if not r[4]]
    if bad:
        print(f"\nreproduce: FAILED - {len(bad)} of {len(rows)} values differ by more than {args.tolerance:g}")
        return 1
    print(f"\nreproduce: OK - {len(rows)} values reproduced within {args.tolerance:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())