"""Closed-loop retraining: champion config + new labelled batches -> challenger -> promote or reject.

Steps (each one logged in a single MLflow run `retrain-<timestamp>`):
  1. validate every new batch (columns, known intents, labels match configs/labels.yaml, text bounds);
     a bad batch stops the run before anything is trained;
  2. fit the champion's classifier config on TRAIN + batches, re-using the champion's frozen embedder and
     KB (retraining fixes the decision layer; the KB stays train-only, so no leakage);
  3. tune the threshold on VAL + shifted VAL (the traffic the model will now see);
  4. score champion and challenger on the fixed clean TEST set and the shifted TEST set;
  5. register the challenger as a new version and apply src/promote.decide: promote (alias champion,
     old champion -> previous) or park it as challenger. The API follows the alias by itself.

Run by the trainer service on a DriftDetected alert, or by hand: python -m src.retraining.retrain
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from src.common.tracking import data_version, git_sha, setup_mlflow
from src.data.labels import add_labels, load_label_config
from src.monitoring.simulate import shifted_split
from src.registry import promote
from src.registry.register import log_and_register
from src.training.evaluate import evaluate_model
from src.training.features import Embedder, build_features, rank_kb, similarity
from src.training.model import EscalationModel
from src.training.train import make_classifier, tune_threshold

BATCH_COLUMNS = ["query", "intent", "label_escalate", "label_rule"]


def validate_batch(batch: pd.DataFrame, labels_cfg: dict, known_intents: set[str], max_len: int = 500) -> None:
    """Same spirit as the Pandera gate: refuse to learn from a batch we can't trust."""
    missing = [c for c in BATCH_COLUMNS if c not in batch.columns]
    if missing:
        raise ValueError(f"batch is missing columns {missing}")
    if batch["query"].isna().any() or (batch["query"].str.strip() == "").any():
        raise ValueError("batch has empty queries")
    if (batch["query"].str.len() > max_len).any():
        raise ValueError(f"batch has queries longer than {max_len} chars")
    unknown = set(batch["intent"]) - known_intents
    if unknown:
        raise ValueError(f"batch has unknown intents {sorted(unknown)}")
    expected = add_labels(batch[["intent"]], labels_cfg)
    if not (expected["label_escalate"].to_numpy() == batch["label_escalate"].to_numpy()).all():
        raise ValueError("batch labels disagree with configs/labels.yaml")


def load_batches(batches_dir: str | Path, labels_cfg: dict, known_intents: set[str]) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(Path(batches_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no labelled batches in {batches_dir}")
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        validate_batch(df, labels_cfg, known_intents)
        frames.append(df[BATCH_COLUMNS])
    return pd.concat(frames, ignore_index=True), [f.name for f in files]


def fit_challenger(champion: EscalationModel, champion_dir: Path, train_parts: list[pd.DataFrame],
                   val_parts: list[pd.DataFrame], params: dict) -> EscalationModel:
    """*_parts are embedded one by one so the (large) train split hits the embedding cache every run;
    only the new batch is encoded fresh."""
    fcfg, seed = params["features"], params["seed"]
    embedder = Embedder(champion.embedder.spec, cache_dir=fcfg["cache_dir"], batch_size=fcfg["batch_size"],
                        local_dir=champion_dir / "embedder")
    kb_intents = champion.kb_intents

    def features(parts):
        df = pd.concat(parts, ignore_index=True)
        q = np.vstack([embedder.encode(p["query"].tolist(), is_query=True) for p in parts])
        s = similarity(q, champion.kb_emb)
        return build_features(q, s, rank_kb(s), kb_intents, df["query"], champion.top_k), df

    clf = make_classifier(champion.meta["classifier"], champion.meta.get("hp", {}), seed)
    X_train, train = features(train_parts)
    clf.fit(X_train, train["label_escalate"].to_numpy())
    X_val, val = features(val_parts)
    prob = clf.predict_proba(X_val)[:, 1]
    threshold = tune_threshold(val["label_escalate"].to_numpy(), prob, params["train"]["threshold_quantiles"])
    meta = {**{k: champion.meta.get(k) for k in ("classifier", "hp", "embedder_key")},
            "reference": "val+shifted", "parent_version": champion.meta.get("model_version")}
    return EscalationModel(embedder, champion.kb, champion.kb_emb, clf, threshold, champion.top_k, meta)


def score_both(model: EscalationModel, test: pd.DataFrame, shifted_test: pd.DataFrame) -> dict:
    return {"test": evaluate_model(model, test)[0], "shifted": evaluate_model(model, shifted_test)[0]}


def run_scores(client, run_id: str) -> tuple[dict, dict]:
    """(challenger, champion) metrics a retrain run logged as `<who>_<split>_<metric>`."""
    out: dict = {"challenger": {}, "champion": {}}
    for key, value in client.get_run(run_id).data.metrics.items():
        parts = key.split("_", 2)
        if len(parts) == 3 and parts[0] in out:
            out[parts[0]].setdefault(parts[1], {})[parts[2]] = value
    if not out["challenger"].get("test") or not out["champion"].get("test"):
        raise ValueError(f"run {run_id} is not a retrain run (no champion_*/challenger_* test metrics)")
    return out["challenger"], out["champion"]


def gate(client, name: str, version: str, tolerance: float) -> tuple[bool, list[str]]:
    """Champion-vs-challenger decision for a retrained version, then promote it or park it as challenger.

    Uses the scores the retrain run logged for *both* models on the same fixed test sets, so a
    separate orchestrator step (Airflow) can run it later without re-scoring anything.

    Idempotent: a version that was already decided returns its recorded decision (safe to retry).
    Refuses (ValueError) if the champion moved since training (e.g. a rollback): the challenger was
    compared with a model that no longer serves, so it must be retrained against the current one.
    """
    mv = client.get_model_version(name, version)
    decided = (mv.tags or {}).get("promotion")
    if decided in ("promoted", "rejected"):
        return decided == "promoted", [f"already decided: {decided}"]
    challenger, champion = run_scores(client, mv.run_id)
    trained_against = client.get_run(mv.run_id).data.params.get("champion_version")
    current = promote.get_alias(client, name, promote.CHAMPION)
    if current is not None and trained_against not in (None, "None", current.version):
        raise ValueError(f"champion is v{current.version} but v{version} was compared with v{trained_against}")
    ok, reasons = promote.decide(challenger, champion, tolerance)
    if ok:
        promote.promote(client, name, version)
    else:
        promote.set_alias(client, name, promote.CHALLENGER, version)
    client.set_model_version_tag(name, version, "promotion", "promoted" if ok else "rejected")
    return ok, reasons


def retrain(champion_dir: str | Path, champion_version: str | None, batches_dir: str, out_dir: str,
            trigger: str = "manual", auto_promote: bool = True) -> dict:
    """Train + score + register a challenger. With auto_promote=False the gate is left to the caller
    (the Airflow DAG runs it as its own task); the version is parked as challenger meanwhile."""
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    mcfg = params["mlflow"]
    processed = Path(params["train"]["splits_dir"])
    train, val, test = (pd.read_parquet(processed / f"{s}.parquet") for s in ("train", "val", "test"))
    labels_cfg = load_label_config(params["split"]["labels"])
    known = set(yaml.safe_load(open(params["split"]["schema"], encoding="utf-8"))["intents"])
    batch, batch_files = load_batches(batches_dir, labels_cfg, known)

    champion_dir = Path(champion_dir)
    champion = EscalationModel.load(champion_dir)
    # champion and challenger share the frozen embedder, so test-set embeddings are computed once
    champion.embedder.cache_dir = Path(params["features"]["cache_dir"])
    challenger = fit_challenger(champion, champion_dir, [train[BATCH_COLUMNS], batch],
                                [val, shifted_split(val, "val")], params)

    shifted_test = shifted_split(test, "test")
    champ_m, chal_m = score_both(champion, test, shifted_test), score_both(challenger, test, shifted_test)

    setup_mlflow(mcfg["tracking_uri"], mcfg["experiment"])
    client, name = mlflow.MlflowClient(), mcfg["registered_model"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dv = data_version([processed / f"{s}.parquet" for s in ("train", "val", "test", "kb")])
    with mlflow.start_run(run_name=f"retrain-{stamp}") as run:
        mlflow.log_params({"trigger": trigger, "champion_version": champion_version, "batches": ",".join(batch_files),
                           "batch_rows": len(batch), "threshold": challenger.threshold,
                           "classifier": challenger.meta["classifier"], "data_version": dv})
        for who, m in (("challenger", chal_m), ("champion", champ_m)):
            for split, values in m.items():
                mlflow.log_metrics({f"{who}_{split}_{k}": v for k, v in values.items()})
        mlflow.set_tags({"stage": "retrain", "trigger": trigger, "git_sha": git_sha(), "data_version": dv})
        run_id = run.info.run_id

    challenger.meta.update({"model_version": f"retrain-{stamp}", "run_id": run_id, "data_version": dv,
                            "git_sha": git_sha(), "batches": batch_files})
    challenger.save(out_dir)
    version = log_and_register(str(out_dir), run_id, name)
    for k, v in promote.metrics_to_tags(chal_m).items():
        client.set_model_version_tag(name, version, k, v)
    client.set_model_version_tag(name, version, "trigger", trigger)
    # the worker treats a batch as used once any version was trained on it (promoted or not)
    client.set_model_version_tag(name, version, "batches", ",".join(batch_files))

    if auto_promote:
        ok, reasons = gate(client, name, version, params["evaluate"]["tolerance"])
    else:
        promote.set_alias(client, name, promote.CHALLENGER, version)
        client.set_model_version_tag(name, version, "promotion", "pending")
        ok, reasons = None, ["gate pending (run by the orchestrator)"]
    return {"version": version, "promoted": ok, "reasons": reasons, "run_id": run_id, "trigger": trigger,
            "batches": batch_files, "champion_version": champion_version,
            "champion": {s: {k: round(champ_m[s][k], 4) for k in ("f1", "pr_auc", "intent_hit_at_1")} for s in champ_m},
            "challenger": {s: {k: round(chal_m[s][k], 4) for k in ("f1", "pr_auc", "intent_hit_at_1")} for s in chal_m},
            "aliases": promote.status(client, name)}


def fetch_version(name: str, version: str) -> Path:
    """Download a registered version and return its EscalationModel directory."""
    from src.serving.model_store import find_model_dir

    return find_model_dir(Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version}")))


def main() -> int:
    """Local run against the current registry champion (falls back to models/champion)."""
    import json

    sys.stdout.reconfigure(encoding="utf-8")
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))["mlflow"]
    setup_mlflow(params["tracking_uri"], params["experiment"])
    current = promote.get_alias(mlflow.MlflowClient(), params["registered_model"], promote.CHAMPION)
    if current is not None:
        champion_dir, version = fetch_version(params["registered_model"], current.version), current.version
    else:
        champion_dir, version = Path("models/champion"), None
    report = retrain(champion_dir, version, "data/new_batches", "models/challenger")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
