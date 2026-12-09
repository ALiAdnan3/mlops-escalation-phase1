"""Retrain the champion's recipe on train + a feedback batch and register it as `challenger`. Owner: C.

    python -m src.retrain --batch data/drift/feedback_train.parquet --out reports/retrain.json
    python -m src.retrain --batch ... --out ... --dry-run       # fit and report, register nothing

Same model spec as the champion (reports/champion.json): same KB, features and classifier settings. The
classifier is fitted on train + batch, the threshold is tuned on the other feedback half (default:
feedback_val.parquet next to the batch). TEST is never read for fitting or tuning; src/promote.py scores it.

Registry: new version of `escalation-model` -> stage Staging + alias `challenger`. Alias `champion` is not
touched, so production does not change. A previous, unpromoted challenger is archived and tagged `rejected`.
Exit 0 done, 2 error. Needs `dvc pull`, the training stack (torch) and DagsHub credentials.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.model import build_deployable, make_pyfunc
from src.modeling import SPLITS, FeatureStore, best_threshold, make_classifier, score_split

ROOT = Path(__file__).resolve().parents[1]
HEAD_FILE = "escalation_model.joblib"           # serving/head.py looks for this name in the model artifacts
NEEDED = ("row_id", "query", "label_escalate", "label_rule")


class RetrainError(Exception):
    pass


def check_feedback(batch: pd.DataFrame, tune: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> None:
    """Refuse a batch that cannot be trained on without leaking evaluation data."""
    forbidden = set(splits["test"]["row_id"]) | set(splits["train"]["row_id"])
    for name, df in (("batch", batch), ("tune", tune)):
        missing = [c for c in NEEDED if c not in df.columns]
        if missing:
            raise RetrainError(f"{name} lacks columns {missing}")
        if not len(df) or set(df["label_escalate"].unique()) != {0, 1}:
            raise RetrainError(f"{name} needs rows of both classes")
        leaked = forbidden & set(df["row_id"])
        if leaked:
            raise RetrainError(f"{name} contains {len(leaked)} rows of the train or test split")
    if set(batch["row_id"]) & set(tune["row_id"]):
        raise RetrainError("batch and tune share rows")


def fit_challenger(spec: dict, cfg: dict, seed: int, store: FeatureStore, batch: pd.DataFrame, tune: pd.DataFrame,
                   embed_cfg: dict, texts: dict | None, embed=None):
    """-> (servable head, metrics). `embed(queries) -> vectors` defaults to the head's own encoder."""
    if spec["kind"] != "features":
        raise RetrainError(f"only retrieval-feature models can be retrained, not {spec['kind']!r}")
    check_feedback(batch, tune, store.splits)
    model = build_deployable({"spec": spec, "estimator": None, "threshold": 0.5}, store, embed_cfg,
                             store.top_k, texts=texts)
    embed = embed or model._embed

    def features(df: pd.DataFrame) -> np.ndarray:
        queries = df["query"].astype(str).tolist()
        return model.features(queries, embed(queries))

    train, val = store.splits["train"], store.splits["val"]
    X_batch, X_tune = features(batch), features(tune)
    X = np.vstack([store.matrix(spec, "train")[0], X_batch])
    y = np.concatenate([train["label_escalate"].to_numpy(), batch["label_escalate"].to_numpy()])
    model.classifier = make_classifier(spec["clf"], cfg["class_weight"], seed).fit(X, y)

    tune_proba = model.classifier.predict_proba(X_tune)[:, 1]
    model.threshold = float(best_threshold(tune["label_escalate"].to_numpy(), tune_proba,
                                           cfg.get("threshold_tol", 0.002)))
    # the batch is drifted copies of val rows: clean val is only honest on the rows it did not take
    unseen = ~val["row_id"].isin(batch["row_id"]).to_numpy()
    val_proba = model.classifier.predict_proba(store.matrix(spec, "val")[0][unseen])[:, 1]
    metrics = {"feedback_val": score_split(tune, tune_proba, model.threshold),
               "val_unseen": score_split(val[unseen], val_proba, model.threshold)}
    return model, {k: {m: round(float(v), 6) for m, v in d.items()} for k, d in metrics.items()}


def log_head(model, client, name: str, run_name: str, params: dict, metrics: dict, run_tags: dict,
             version_tags: dict, probe_queries: list[str], probe_emb: np.ndarray) -> tuple[str, str]:
    """Log an MLflow run, register the head as a new version, verify the uploaded copy. -> (version, run_id).
    No alias or stage is set here."""
    import mlflow
    from mlflow.models import infer_signature

    example = pd.DataFrame({"query": probe_queries[:5]})
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=run_name) as run:
        path = Path(tmp) / HEAD_FILE
        joblib.dump(model, path)
        mlflow.log_params(params)
        mlflow.set_tags(run_tags)
        mlflow.log_metrics({f"{split}_{k}": v for split, d in metrics.items() for k, v in d.items()})
        local = (model.predict_proba(probe_queries[:5], probe_emb[:5])[:, 1] >= model.threshold).astype(int)
        info = mlflow.pyfunc.log_model(artifact_path="model", python_model=make_pyfunc(),
                                       artifacts={"model": str(path)}, code_paths=[str(ROOT / "src")],
                                       signature=infer_signature(example, local), registered_model_name=name)
        version = getattr(info, "registered_model_version", None)
        if version is None:
            version = max(client.search_model_versions(f"run_id='{run.info.run_id}'"),
                          key=lambda v: int(v.version)).version
        run_id = run.info.run_id
    version = str(version)
    for key, value in version_tags.items():
        client.set_model_version_tag(name, version, key, str(value))

    with tempfile.TemporaryDirectory() as tmp:              # the copy serving will download
        local_dir = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{version}", dst_path=tmp))
        loaded = joblib.load(local_dir / "artifacts" / HEAD_FILE)
        if not np.allclose(loaded.predict_proba(probe_queries, probe_emb), model.predict_proba(probe_queries, probe_emb)):
            raise RetrainError(f"registry copy of v{version} predicts differently from the fitted model")
    return version, run_id


def register_challenger(model, client, name: str, run_name: str, params: dict, metrics: dict, tags: dict,
                        probe_queries: list[str], probe_emb: np.ndarray) -> dict:
    """Register the head as alias `challenger` (Staging); the previous challenger is retired."""
    from src.register import alias_version

    champion = alias_version(client, name, "champion")
    previous = alias_version(client, name, "challenger")
    version, run_id = log_head(model, client, name, run_name, params, metrics,
                               {**tags, "stage": "retrain", "owner": "member-C"}, tags, probe_queries, probe_emb)
    client.transition_model_version_stage(name, version, stage="Staging")
    client.set_registered_model_alias(name, "challenger", version)
    if previous and previous not in (version, champion):
        # tagged so src.rollback never restores a model that did not pass promotion
        client.set_model_version_tag(name, previous, "rejected", f"superseded by v{version}")
        client.transition_model_version_stage(name, previous, stage="Archived")
    return {"version": version, "run_id": run_id, "champion_version": champion, "replaced_challenger": previous}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--tune", default=None, help="default: feedback_val.parquet next to --batch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        from src.baseline import data_version, file_md5, git_sha, resolve_tracking_uri

        params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
        seed, cfg, fcfg = params["seed"], params["train"], params["features"]
        spec = json.loads(Path(cfg["champion_report"]).read_text(encoding="utf-8"))["spec"]
        batch_path = Path(a.batch)
        tune_path = Path(a.tune) if a.tune else batch_path.with_name("feedback_val.parquet")
        proc, fdir = Path(cfg["splits_dir"]), Path(cfg["features_dir"])
        splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLITS}
        batch, tune = pd.read_parquet(batch_path), pd.read_parquet(tune_path)
        store = FeatureStore(splits, pd.read_parquet(cfg["kb"]), fdir, seed,
                             top_k=cfg["retrieval"]["top_k"], loo_mask=cfg["retrieval"]["loo_mask"])
        m = fcfg["embedding_models"][spec["model"]]
        embed_cfg = {"hf_id": m["hf_id"], "revision": str(m["revision"]), "query_prefix": m.get("query_prefix", ""),
                     "max_seq_length": int(fcfg["max_seq_length"])}
        validated = pd.read_parquet(fcfg["validated"], columns=["row_id", "response"])
        texts = dict(zip(validated["row_id"], validated["response"]))

        print(f"retrain: train {len(splits['train'])} + batch {len(batch)} rows, threshold on {len(tune)} rows")
        model, metrics = fit_challenger(spec, cfg, seed, store, batch, tune, embed_cfg, texts)
        dv = data_version([proc / f"{s}.parquet" for s in (*SPLITS, "kb")] + [fdir / "meta.json"])
        report = {"status": "dry_run" if a.dry_run else "registered", "registered_model": cfg["registered_model"],
                  "spec": spec, "threshold": round(model.threshold, 6), "metrics": metrics, "data_version": dv,
                  "batch": {"path": batch_path.as_posix(), "rows": len(batch), "md5": file_md5(batch_path)},
                  "tune": {"path": tune_path.as_posix(), "rows": len(tune), "md5": file_md5(tune_path)}}

        if not a.dry_run:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))
            mlflow.set_experiment(cfg["mlflow_experiment"])
            probe = splits["val"]["query"].astype(str).head(64).tolist()
            probe_emb = np.load(fdir / spec["model"] / "queries_val.npy")[:64]
            run_name = f"retrain-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
            tags = {"data_version": dv, "git_sha": git_sha(), "threshold": f"{model.threshold:.6f}",
                    "model_kind": spec["kind"], "batch_md5": report["batch"]["md5"],
                    "val_unseen_f1": f"{metrics['val_unseen']['f1']:.4f}"}
            run_params = {"batch_rows": len(batch), "tune_rows": len(tune), "train_rows": len(splits["train"]),
                          "spec": json.dumps(spec, sort_keys=True)}
            report.update(register_challenger(model, MlflowClient(), cfg["registered_model"], run_name,
                                              run_params, metrics, tags, probe, probe_emb))
            report["run_name"] = run_name
    except Exception as exc:  # noqa: BLE001 - the workflow only needs a clear message and a non-zero exit
        print(f"retrain: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    where = "not registered (dry run)" if a.dry_run else f"registered v{report['version']} as challenger"
    print(f"retrain: {where}; threshold {report['threshold']:.4f}; clean val (unseen rows) F1 {metrics['val_unseen']['f1']:.4f}, "
          f"feedback_val F1 {metrics['feedback_val']['f1']:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
