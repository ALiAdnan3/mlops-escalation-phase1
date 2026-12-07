"""Build the CI report (job summary + PR comment) from job results and their outputs. Owner: B.

    python scripts/ci_report.py --needs needs.json --dir ci-out --out report.md [--sha <sha>]

`needs.json` is `${{ toJSON(needs) }}` from the report job. `ci-out/` holds what each job uploaded:
`<job>.txt` (one detail line), plus `gate.json`, `gate.log`, `parity.log`. A stub gate or parity check
(prints STUB or writes "stub": true) is shown as a warning, never as a plain green pass, so a green run
can never silently mean "not implemented".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MARKER = "<!-- ci-report -->"
# job id -> label, in display order
CHECKS = [
    ("tests", "Tests (Python 3.11, CPU-only deps)"),
    ("data-validation", "Data validation (ingest + validate)"),
    ("gate", "DVC data in sync + eval gate + ONNX parity"),
    ("head-py312", "Head loads and scores the same on Python 3.12"),
    ("serving-py312", "Serving tests + Vercel bundle on Python 3.12"),
    ("docker", "Dockerfile.serve build + smoke test"),
    ("prompt-gate", "Prompt gate (only when prompts/ or the reply code change)"),
]
ICON = {"success": "✅", "failure": "❌", "cancelled": "⏹️", "skipped": "⏭️", "stub": "⚠️"}


def _read(d: Path, name: str) -> str:
    p = d / name
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else ""


def is_stub(json_text: str, log_text: str) -> bool:
    try:
        if json.loads(json_text or "{}").get("stub") is True:
            return True
    except (ValueError, AttributeError):
        pass
    return "STUB" in log_text


def gate_details(d: Path) -> list[str]:
    """Readable lines from gate.json (format owned by C's src/gate.py; rendered generically)."""
    raw = _read(d, "gate.json")
    if not raw:
        return []
    try:
        g = json.loads(raw)
    except ValueError:
        return ["gate.json is not valid JSON"]
    if g.get("stub"):
        return []
    lines = []
    rows = []
    for key in ("metrics", "candidate_metrics", "checks"):
        val = g.get(key)
        if isinstance(val, dict):
            for k, v in val.items():
                rows.append(f"| {key}.{k} | {json.dumps(v) if not isinstance(v, (int, float, str)) else v} |")
        elif isinstance(val, list):
            for item in val:
                rows.append(f"| {key} | {json.dumps(item)} |")
    if rows:
        lines += ["| Gate field | Value |", "| --- | --- |", *rows]
    else:
        lines.append("```json\n" + json.dumps(g, indent=2)[:3000] + "\n```")
    return lines


def build(needs: dict, d: Path, sha: str = "") -> tuple[str, bool]:
    """-> (markdown, all_ok). all_ok is False if any job failed or was cancelled."""
    gate_stub = is_stub(_read(d, "gate.json"), _read(d, "gate.log"))
    parity_stub = "STUB" in _read(d, "parity.log")

    rows, all_ok, any_stub = [], True, False
    for job, label in CHECKS:
        if job not in needs:
            continue
        result = needs[job].get("result", "skipped")
        detail = _read(d, f"{job}.txt").splitlines()[0] if _read(d, f"{job}.txt") else ""
        icon = ICON.get(result, "❔")
        if result in ("failure", "cancelled"):
            all_ok = False
        if job == "gate" and result == "success" and (gate_stub or parity_stub):
            icon, any_stub = ICON["stub"], True
            stubs = " and ".join(n for n, s in (("gate", gate_stub), ("parity", parity_stub)) if s)
            detail = f"**STUB {stubs}: not evaluating anything yet.** " + detail
        rows.append(f"| {icon} | {label} | {detail or result} |")

    head = f"## CI report{f' for `{sha[:7]}`' if sha else ''}"
    verdict = ("**All checks passed.**" if all_ok and not any_stub else
               "**All checks passed, but some are stubs** (see ⚠️): green here does not mean the model was evaluated."
               if all_ok else "**Some checks failed.** Open the failed job for the log.")
    out = [MARKER, head, "", verdict, "", "| | Check | Detail |", "| --- | --- | --- |", *rows]
    extra = gate_details(d)
    if extra:
        out += ["", "<details><summary>Eval gate report</summary>", "", *extra, "", "</details>"]
    return "\n".join(out) + "\n", all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--needs", required=True)
    ap.add_argument("--dir", default="ci-out")
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--sha", default="")
    a = ap.parse_args(argv)
    needs = json.loads(Path(a.needs).read_text(encoding="utf-8"))
    md, _ = build(needs, Path(a.dir), a.sha)
    Path(a.out).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
