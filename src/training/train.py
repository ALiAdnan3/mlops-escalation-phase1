"""Stage `train` (Member C, task C4): small sweep, one MLflow run per config, champion picked on val F1.

Grid (params.yaml -> train.grid): embedder x top_k x classifier configs. For every config:
  fit on TRAIN -> tune the decision threshold on VAL (max F1, like the baseline's tau) -> log val metrics.
The best config by val F1 (ties: val PR-AUC, then grid order) is saved as models/champion/.
TEST is not touched here; evaluate.py scores it once.

Retrieval metrics depend only on the embedder (the classifier doesn't re-rank), so they are computed
once per embedder and logged on each of its runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.tracking import data_version, flatten, git_sha, setup_mlflow
from src.training.features import Embedder, EmbeddingSpec, build_features, rank_kb, similarity
from src.training.metrics import escalation_metrics, first_hit_ranks, recall_by_rule, retrieval_metrics
from src.training.model import EscalationModel


def make_classifier(name: str, hp: dict, seed: int):
    if name == "logreg":
        # embedding dims and the scalar features live on different scales -> standardise for LR
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed, **hp))
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed, **hp)
    raise ValueError(f"unknown classifier {name!r}")


def tune_threshold(y: np.ndarray, prob: np.ndarray, n_quantiles: int) -> float:
    """Threshold that maximises F1 on the given (validation) split; first best wins, so it's deterministic."""
    candidates = np.unique(np.quantile(prob, np.linspace(0, 1, n_quantiles)))
    f1s = [escalation_metrics(y, (prob >= t).astype(int), prob)["f1"] for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def embed_split(embedder: Embedder, kb_emb: np.ndarray, kb_intents: np.ndarray, df: pd.DataFrame) -> dict:
    q = embedder.encode(df["query"].tolist(), is_query=True)
    scores = similarity(q, kb_emb)
    return {"q": q, "scores": scores, "order": rank_kb(scores)}


def split_retrieval_metrics(df: pd.DataFrame, order: np.ndarray, kb_intents: np.ndarray) -> dict:
    in_kb = (df["label_rule"] != "R3").to_numpy()      # R3 queries have no correct answer in the KB
    return retrieval_metrics(first_hit_ranks(kb_intents[order[in_kb]], df["intent"].to_numpy()[in_kb]))


def score_config(clf, X_val: np.ndarray, val: pd.DataFrame, n_quantiles: int) -> tuple[float, dict]:
    y = val["label_escalate"].to_numpy()
    prob = clf.predict_proba(X_val)[:, 1]
    thr = tune_threshold(y, prob, n_quantiles)
    pred = (prob >= thr).astype(int)
    return thr, {**escalation_metrics(y, pred, prob), **recall_by_rule(val["label_rule"], pred)}


def hp_desc(hp: dict) -> str:
    return "-".join(f"{k}{v}" for k, v in hp.items()).replace("learning_rate", "lr").replace("max_", "")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")   # mlflow prints emoji; Windows piped stdout is cp1252
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    cfg, fcfg, mcfg, seed = params["train"], params["features"], params["mlflow"], params["seed"]
    processed = Path(cfg["splits_dir"])
    train, val = (pd.read_parquet(processed / f"{s}.parquet") for s in ("train", "val"))
    kb = pd.read_parquet(cfg["kb"])
    kb_intents = kb["intent"].to_numpy()
    y_train = train["label_escalate"].to_numpy()

    dv = data_version([processed / f"{s}.parquet" for s in ("train", "val", "test", "kb")])
    sha = git_sha()
    uri = setup_mlflow(mcfg["tracking_uri"], mcfg["experiment"])
    print(f"train: MLflow -> {uri}, data_version {dv}")

    results, best = [], None
    for emb_key in cfg["grid"]["embedder"]:
        spec = EmbeddingSpec.from_params(fcfg["embedders"][emb_key])
        embedder = Embedder(spec, cache_dir=fcfg["cache_dir"], batch_size=fcfg["batch_size"])
        kb_emb = embedder.encode(kb["text"].tolist(), is_query=False)
        tr, va = (embed_split(embedder, kb_emb, kb_intents, df) for df in (train, val))
        val_retrieval = split_retrieval_metrics(val, va["order"], kb_intents)

        for top_k in cfg["grid"]["top_k"]:
            X_tr = build_features(tr["q"], tr["scores"], tr["order"], kb_intents, train["query"], top_k)
            X_va = build_features(va["q"], va["scores"], va["order"], kb_intents, val["query"], top_k)

            for clf_name, configs in cfg["grid"]["classifiers"].items():
                for hp in configs:
                    run_name = f"train-{clf_name}-{emb_key}-k{top_k}-{hp_desc(hp)}"
                    clf = make_classifier(clf_name, hp, seed).fit(X_tr, y_train)
                    thr, esc = score_config(clf, X_va, val, cfg["threshold_quantiles"])
                    metrics = {**val_retrieval, **esc}

                    with mlflow.start_run(run_name=run_name) as run:
                        mlflow.log_params(flatten(params))
                        mlflow.log_params({"run.embedder": emb_key, "run.embedding_revision": spec.revision,
                                           "run.top_k": top_k, "run.classifier": clf_name,
                                           **{f"run.{k}": v for k, v in hp.items()},
                                           "threshold": thr, "data_version": dv})
                        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
                        mlflow.set_tags({"git_sha": sha, "data_version": dv, "stage": "train",
                                         "model": f"{clf_name}+{emb_key}", "owner": "member-C"})
                        run_id = run.info.run_id

                    row = {"run_name": run_name, "run_id": run_id, "embedder": emb_key, "top_k": top_k,
                           "classifier": clf_name, "hp": hp, "threshold": thr,
                           "val": {k: round(v, 6) for k, v in metrics.items()}}
                    results.append(row)
                    print(f"train: {run_name:<45} val_f1={metrics['f1']:.4f} pr_auc={metrics['pr_auc']:.4f}")

                    key = (metrics["f1"], metrics["pr_auc"])
                    if best is None or key > best["key"]:           # strict '>' keeps the earliest on ties
                        best = {"key": key, "row": row, "clf": clf, "embedder": embedder, "kb_emb": kb_emb}

    row = best["row"]
    meta = {"model_version": row["run_name"], "run_id": row["run_id"], "classifier": row["classifier"],
            "hp": row["hp"], "embedder_key": row["embedder"], "data_version": dv, "git_sha": sha,
            "val_metrics": row["val"]}
    model = EscalationModel(best["embedder"], kb, best["kb_emb"], best["clf"], row["threshold"], row["top_k"], meta)
    model.save(cfg["output_dir"])
    with mlflow.start_run(run_id=row["run_id"]):
        mlflow.set_tag("champion_candidate", "true")

    summary = {"data_version": dv, "selected": row["run_name"], "selection": "max val F1, then val PR-AUC",
               "runs": sorted(results, key=lambda r: (-r["val"]["f1"], -r["val"]["pr_auc"]))}
    Path(cfg["summary"]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"train: champion {row['run_name']} (val F1 {row['val']['f1']:.4f}) -> {cfg['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
