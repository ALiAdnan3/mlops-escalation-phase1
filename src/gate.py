"""Eval gate: a candidate head against the production benchmark on the fixed clean test split. Owner: C.

    python -m src.gate --candidate <head.joblib> --benchmark benchmarks/production.json --out reports/gate.json

Fails when any metric in the benchmark's `tolerances` is below `benchmark - tolerance` (test F1 0.005,
recall_R2 0.01, PR-AUC 0.005). Retrieval heads are scored from the cached query embeddings of the training
path (data/features), so the result is exact and needs no encoder; the head brings its own KB and threshold.

Exit codes: 0 pass, 1 fail, 2 error (missing input, or the data/embeddings are not the benchmarked ones).
An error is never a pass. Needs `dvc pull` (data/processed, data/features, the candidate).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DATA_FILES = ("train", "val", "test", "kb")      # what the benchmark's data_version hashes, plus features meta


class GateError(Exception):
    pass


def compare(got: dict, bench: dict) -> list[dict]:
    """One entry per benchmark tolerance: {metric, value, benchmark, minimum, passed}."""
    out = []
    for name, tol in bench["tolerances"].items():
        if name not in got or name not in bench["test"]:
            raise GateError(f"metric {name} has a tolerance but cannot be compared")
        ref = float(bench["test"][name])
        minimum = ref - float(tol)
        value = float(got[name])
        out.append({"metric": name, "value": round(value, 6), "benchmark": ref, "minimum": round(minimum, 6),
                    "passed": bool(value >= minimum - 1e-9)})          # NaN compares False -> fails
    if not out:
        raise GateError("the benchmark lists no tolerances; there is nothing to gate on")
    return out


def _require(*paths: Path) -> None:
    for p in paths:
        if not p.is_file():
            raise GateError(f"{p} not found (`dvc pull`)")


def _cached_embeddings(model, params: dict, n_rows: int) -> np.ndarray:
    """The training-path embeddings of the test queries, only if they were made with the head's encoder."""
    feats = params["features"]
    embed = model.embed
    key = next((k for k, m in feats["embedding_models"].items() if m["hf_id"] == embed["hf_id"]), None)
    if key is None:
        raise GateError(f"no params features.embedding_models entry for {embed['hf_id']}")
    cfg = feats["embedding_models"][key]
    want = {"revision": cfg["revision"], "query_prefix": cfg.get("query_prefix", ""),
            "max_seq_length": feats["max_seq_length"]}
    for name, value in want.items():
        if str(embed.get(name, "")) != str(value):
            raise GateError(f"head was built with {name}={embed.get(name)!r}, the cached features use {value!r}")
    path = Path(feats["output_dir"]) / key / "queries_test.npy"
    _require(path)
    emb = np.load(path)
    if len(emb) != n_rows:
        raise GateError(f"{path} has {len(emb)} rows, test has {n_rows}; stale cache")
    return emb


def evaluate(candidate: Path, bench: dict, params: dict) -> dict:
    """-> {"passed", "metrics", "checks", "data_version", "threshold"} for one candidate file."""
    import joblib
    import pandas as pd

    from src.baseline import data_version
    from src.metrics import escalation_metrics, recall_by_rule

    splits_dir = Path(params["features"]["splits_dir"])
    files = [splits_dir / f"{s}.parquet" for s in DATA_FILES]
    files.append(Path(params["features"]["output_dir"]) / "meta.json")
    _require(candidate, *files)
    version = data_version(files)
    if version != bench["data_version"]:
        raise GateError(f"data_version {version} differs from the benchmark's {bench['data_version']}: "
                        "the test split or features changed, so the numbers are not comparable")

    test = pd.read_parquet(splits_dir / "test.parquet")
    queries = test["query"].astype(str).tolist()
    model = joblib.load(candidate)
    if getattr(model, "embed", None):
        proba = model.predict_proba(queries, _cached_embeddings(model, params, len(test)))[:, 1]
    else:                                                        # text pipeline: raw queries in
        proba = model.predict_proba(queries)[:, 1]
    pred = (proba >= model.threshold).astype(int)
    labels = test["label_escalate"].to_numpy()
    metrics = {**escalation_metrics(labels, pred, proba),
               **recall_by_rule(test["label_rule"].astype(str).to_numpy(), pred)}
    checks = compare(metrics, bench)
    return {"passed": all(c["passed"] for c in checks), "data_version": version,
            "threshold": round(float(model.threshold), 6),
            "metrics": {k: round(v, 6) for k, v in metrics.items()}, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.yaml")
    a = ap.parse_args(argv)

    report = {"passed": False, "candidate": a.candidate, "benchmark": a.benchmark}
    try:
        import yaml
        bench = json.loads(Path(a.benchmark).read_text(encoding="utf-8"))
        params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
        report["benchmark_version"] = bench.get("version")
        report.update(evaluate(Path(a.candidate), bench, params))
        code = 0 if report["passed"] else 1
    except Exception as exc:  # noqa: BLE001 - an uncaught exception would exit 1, which means "worse model"
        report["error"] = f"{type(exc).__name__}: {exc}"
        code = 2

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if code == 2:
        print(f"gate: ERROR {report['error']}", file=sys.stderr)
        return code
    for c in report["checks"]:
        print(f"[{'ok' if c['passed'] else 'FAIL'}] test {c['metric']} {c['value']:.6f} "
              f"(minimum {c['minimum']:.6f}, benchmark v{report['benchmark_version']} {c['benchmark']:.6f})")
    print(f"gate: {'PASSED' if code == 0 else 'FAILED'} {a.candidate}")
    return code


if __name__ == "__main__":
    sys.exit(main())
