"""Register a deliberately broken model version for the rollback drill. Owner: C.

    python -m src.weak_model --out reports/weak_model.json            # registers in the MLflow registry
    python -m src.weak_model --out ... --dry-run --save head.joblib   # build locally, register nothing

The champion's recipe fitted on SHUFFLED training labels (a stand-in for a broken data join), threshold 0.5.
It must fail scripts/canary.py. The new version gets no alias and no stage, and is tagged `rejected`, so
src.promote refuses it and src.rollback never restores it. It reaches production only when forced:
retrain.yml input `drill_bad_version` = the version printed here.
Exit 0 done, 2 error. Needs `dvc pull` and, unless --dry-run, DagsHub credentials.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.model import build_deployable
from src.modeling import SPLITS, FeatureStore, make_classifier, score_split
from src.retrain import log_head

REASON = "rollback drill only: trained on shuffled labels"


def fit_weak(spec: dict, cfg: dict, seed: int, store: FeatureStore, embed_cfg: dict, texts: dict):
    """-> (head, {"val": metrics})."""
    head = build_deployable({"spec": spec, "estimator": None, "threshold": 0.5}, store, embed_cfg, store.top_k,
                            texts=texts)
    labels = store.splits["train"]["label_escalate"].to_numpy()
    shuffled = np.random.default_rng(seed).permutation(labels)
    head.classifier = make_classifier(spec["clf"], cfg["class_weight"], seed).fit(store.matrix(spec, "train")[0],
                                                                                  shuffled)
    head.threshold = 0.5
    proba = head.classifier.predict_proba(store.matrix(spec, "val")[0])[:, 1]
    scores = score_split(store.splits["val"], proba, head.threshold)
    return head, {"val": {k: round(float(v), 6) for k, v in scores.items()}}


def register_weak(head, client, name: str, metrics: dict, data_version: str, probe_queries: list[str],
                  probe_emb: np.ndarray) -> dict:
    """New version with tags only: no alias, no stage, champion and challenger untouched."""
    tags = {"data_version": data_version, "threshold": f"{head.threshold:.6f}", "drill": "true", "rejected": REASON}
    version, run_id = log_head(head, client, name, "drill-weak-model", {"labels": "shuffled"}, metrics,
                               {"stage": "drill", "owner": "member-C", "data_version": data_version}, tags,
                               probe_queries, probe_emb)
    return {"version": version, "run_id": run_id}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save", default=None, help="also write the head to this file")
    a = ap.parse_args(argv)

    try:
        from src.baseline import data_version, resolve_tracking_uri

        params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
        seed, cfg, fcfg = params["seed"], params["train"], params["features"]
        spec = json.loads(Path(cfg["champion_report"]).read_text(encoding="utf-8"))["spec"]
        proc, fdir = Path(cfg["splits_dir"]), Path(cfg["features_dir"])
        splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLITS}
        store = FeatureStore(splits, pd.read_parquet(cfg["kb"]), fdir, seed,
                             top_k=cfg["retrieval"]["top_k"], loo_mask=cfg["retrieval"]["loo_mask"])
        m = fcfg["embedding_models"][spec["model"]]
        embed_cfg = {"hf_id": m["hf_id"], "revision": str(m["revision"]), "query_prefix": m.get("query_prefix", ""),
                     "max_seq_length": int(fcfg["max_seq_length"])}
        validated = pd.read_parquet(fcfg["validated"], columns=["row_id", "response"])
        head, metrics = fit_weak(spec, cfg, seed, store, embed_cfg,
                                 dict(zip(validated["row_id"], validated["response"])))
        dv = data_version([proc / f"{s}.parquet" for s in (*SPLITS, "kb")] + [fdir / "meta.json"])
        report = {"status": "dry_run" if a.dry_run else "registered", "registered_model": cfg["registered_model"],
                  "reason": REASON, "metrics": metrics, "data_version": dv}
        if a.save:
            joblib.dump(head, a.save)
        if not a.dry_run:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))
            mlflow.set_experiment(cfg["mlflow_experiment"])
            probe = splits["val"]["query"].astype(str).head(64).tolist()
            probe_emb = np.load(fdir / spec["model"] / "queries_val.npy")[:64]
            report.update(register_weak(head, MlflowClient(), cfg["registered_model"], metrics, dv, probe, probe_emb))
    except Exception as exc:  # noqa: BLE001
        print(f"weak_model: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    where = "not registered (dry run)" if a.dry_run else f"registered v{report['version']} (drill_bad_version)"
    print(f"weak_model: {where}; val F1 {metrics['val']['f1']:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
