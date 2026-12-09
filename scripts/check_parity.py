"""ONNX serving path vs the training path. Owner: C.

    python scripts/check_parity.py [--n 0] [--out reports/parity.json]      # --n 0 = all val queries

Checks (exit 0 all pass, 1 a check failed, 2 inputs missing or inconsistent):
  assets   encoder.onnx / tokenizer.json match the sha256 in encoder_meta.json; meta matches the head's
           embedding model (hf_id, revision, prefix, max_seq_length)
  head     the registered head, fed the CACHED training embeddings of all val queries, reproduces the val F1 in
           reports/registered_metrics.json (the artifact is the trained model)
  cosine   ONNX embeddings vs the cached sentence-transformers embeddings of the val queries: min cosine >= 0.999
  decision identical escalate decisions >= 99.5 %
  quality_f1, quality_recall_R2, quality_pr_auc
           the test split scored through the ONNX path stays within the tolerances of benchmarks/production.json
Also reports (not a check) the probability differences, top-1 KB match agreement and single-query encode latency.
Probability is report-only: with the int8 encoder about 3 % of queries move by more than 0.02 while decisions and
quality hold; the earlier "max diff <= 0.02" check was dropped for that reason. Needs `dvc pull`
(data/features, data/processed, models/, serving/assets) and no network, no torch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Missing(Exception):
    pass


def f1_score(y, pred) -> float:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def run_checks(model, queries: list[str], onnx_emb: np.ndarray, cached_emb: np.ndarray,
               min_cos: float = 0.999, min_agree: float = 0.995) -> dict:
    """Pure comparison of the two embedding paths through the same head."""
    cos = (onnx_emb * cached_emb).sum(axis=1) / (np.linalg.norm(onnx_emb, axis=1) * np.linalg.norm(cached_emb, axis=1))
    p_cached = model.predict_proba(queries, cached_emb)[:, 1]
    p_onnx = model.predict_proba(queries, onnx_emb)[:, 1]
    diff = np.abs(p_cached - p_onnx)
    agree = float(((p_cached >= model.threshold) == (p_onnx >= model.threshold)).mean())
    out = {"n": len(queries), "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()),
           "prob_max_abs_diff": float(diff.max()), "prob_share_over_0_02": float((diff > 0.02).mean()),
           "decision_agreement": agree}
    try:
        a = [m[0]["kb_id"] for m in model.top_matches(cached_emb, 1)]
        b = [m[0]["kb_id"] for m in model.top_matches(onnx_emb, 1)]
        out["top1_kb_agreement"] = float(np.mean([x == y for x, y in zip(a, b)]))
    except ValueError:
        out["top1_kb_agreement"] = None                 # head without KB ids (pre-P2 artifact)
    out["checks"] = {"cosine": out["cosine_min"] >= min_cos, "decision": agree >= min_agree}
    return out


def quality_checks(model, queries: list[str], emb: np.ndarray, labels, rules, bench: dict) -> tuple[dict, dict]:
    """Metrics of the ONNX path on the benchmark split, each at least `benchmark - tolerance`."""
    from src.metrics import escalation_metrics, recall_by_rule

    p = model.predict_proba(queries, emb)[:, 1]
    pred = (p >= model.threshold).astype(int)
    got = {**escalation_metrics(labels, pred, p), **recall_by_rule(rules, pred)}
    report, checks = {}, {}
    for name, tol in bench["tolerances"].items():
        if name not in got or name not in bench["test"]:
            raise Missing(f"metric {name} is in the benchmark tolerances but cannot be compared")
        ref = float(bench["test"][name])
        report[name] = {"value": round(got[name], 6), "benchmark": ref, "tolerance": float(tol)}
        checks[f"quality_{name}"] = bool(got[name] >= ref - float(tol) - 1e-9)
    return report, checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--assets", default="serving/assets")
    ap.add_argument("--head", default=None, help="default: params register.model")
    ap.add_argument("--benchmark", default="benchmarks/production.json")
    ap.add_argument("--n", type=int, default=0, help="val queries to compare; 0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--min-agree", type=float, default=0.995)
    ap.add_argument("--f1-tol", type=float, default=2e-3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        return _run(a)
    except Missing as exc:
        print(f"check_parity: ERROR {exc}", file=sys.stderr)
        return 2


def _write(a, results: dict) -> None:
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


def _run(a) -> int:
    import hashlib

    import joblib
    import pandas as pd
    import yaml

    from serving.onnx_encoder import ENCODER_FILE, META_FILE, TOKENIZER_FILE, OnnxEncoder

    params = yaml.safe_load(open(a.params, encoding="utf-8"))
    head_path = Path(a.head or params["register"]["model"])
    asset_dir = Path(a.assets)
    for f in (head_path, asset_dir / ENCODER_FILE, asset_dir / TOKENIZER_FILE, asset_dir / META_FILE):
        if not f.exists():
            raise Missing(f"{f} not found (`dvc pull`, or run scripts/export_onnx.py)")
    model = joblib.load(head_path)
    embed = getattr(model, "embed", None)
    if not embed:
        raise Missing(f"{head_path} is not a retrieval head (no embedding model)")
    meta = json.loads((asset_dir / META_FILE).read_text(encoding="utf-8"))

    results, checks = {}, {}
    # ---- assets
    bad = []
    for fname in (ENCODER_FILE, TOKENIZER_FILE):
        h = hashlib.sha256((asset_dir / fname).read_bytes()).hexdigest()
        if h != meta["sha256"].get(fname):
            bad.append(f"{fname} sha256 differs from encoder_meta.json")
    for k in ("hf_id", "revision", "query_prefix", "max_seq_length"):
        if str(meta.get(k)) != str(embed.get(k)):
            bad.append(f"meta {k}={meta.get(k)!r} but head uses {embed.get(k)!r}")
    checks["assets"] = not bad
    results["assets_problems"] = bad
    if bad:                                   # do not load assets that are not the ones the meta describes
        results["checks"], results["passed"] = checks, False
        print("[FAIL] assets\n  " + "\n  ".join(bad))
        _write(a, results)
        print("check_parity: FAILED")
        return 1

    # ---- data
    key = next((n for n, m in params["features"]["embedding_models"].items() if m["hf_id"] == embed["hf_id"]), None)
    if key is None:
        raise Missing(f"no params features.embedding_models entry for {embed['hf_id']}")
    fdir = Path(params["features"]["output_dir"]) / key
    cached_path = fdir / "queries_val.npy"
    val_path = Path(params["features"]["splits_dir"]) / "val.parquet"
    test_path = Path(params["features"]["splits_dir"]) / "test.parquet"
    bench_path = Path(a.benchmark)
    for f in (cached_path, val_path, test_path, bench_path):
        if not f.exists():
            raise Missing(f"{f} not found (`dvc pull`)")
    cached_all = np.load(cached_path)
    val = pd.read_parquet(val_path)
    if len(val) != len(cached_all):
        raise Missing(f"{cached_path} has {len(cached_all)} rows, val has {len(val)}; stale cache")
    queries_all = val["query"].astype(str).tolist()

    # ---- head == trained model (all val, cached embeddings)
    p_all = model.predict_proba(queries_all, cached_all)[:, 1]
    f1 = f1_score(val["label_escalate"].to_numpy(), (p_all >= model.threshold).astype(int))
    rep_path = Path(params["evaluate"]["metrics"])
    results["head_val_f1"] = round(f1, 6)
    if rep_path.exists():
        ref = json.loads(rep_path.read_text(encoding="utf-8"))["val"]["f1"]
        results["report_val_f1"] = ref
        checks["head"] = abs(f1 - ref) <= a.f1_tol
    else:
        checks["head"] = False
        results["head_problem"] = f"{rep_path} missing"

    # ---- ONNX vs cached
    enc = OnnxEncoder.from_dir(asset_dir)
    n = len(val) if a.n <= 0 else min(a.n, len(val))
    idx = np.sort(np.random.default_rng(a.seed).choice(len(val), size=n, replace=False))
    qs = [queries_all[i] for i in idx]
    res = run_checks(model, qs, enc.encode(qs), cached_all[idx], a.min_cos, a.min_agree)
    checks.update(res.pop("checks"))
    results.update(res)

    # ---- quality of the ONNX path against the production benchmark (test split)
    test = pd.read_parquet(test_path)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    test_qs = test["query"].astype(str).tolist()
    results["quality_test"], quality = quality_checks(
        model, test_qs, enc.encode(test_qs), test["label_escalate"].to_numpy(),
        test["label_rule"].astype(str).to_numpy(), bench)
    checks.update(quality)

    # ---- latency (informational)
    times = []
    for q in qs[:50]:
        t0 = time.perf_counter()
        enc.encode([q])
        times.append((time.perf_counter() - t0) * 1000)
    results["encode_ms_p50"] = round(float(np.percentile(times, 50)), 1)
    results["encode_ms_p95"] = round(float(np.percentile(times, 95)), 1)
    results["encoder"] = {"int8": meta.get("int8"), "size_mb": meta.get("size_mb")}
    results["head_file"] = str(head_path)
    results["checks"] = checks
    results["passed"] = all(checks.values())

    for name, ok in checks.items():
        print(f"[{'ok' if ok else 'FAIL'}] {name}")
    print(json.dumps({k: v for k, v in results.items() if k != "checks"}, indent=2))
    _write(a, results)
    print("check_parity: " + ("OK" if results["passed"] else "FAILED"))
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
