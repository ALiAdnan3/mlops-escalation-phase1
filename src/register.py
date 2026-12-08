"""Stage `register` (Member C): package the champion as an MLflow pyfunc and register it.

Runs only after `evaluate`, so the registered version always has its test metrics.
The model takes a DataFrame with a `query` column (or a list of strings) and returns 0/1 (1 = escalate).
Registry: `escalation-model`, new version -> stage `register.stage` (default Production) + alias `champion`;
every other Staging/Production version is archived, except the one carrying alias `challenger`.
Then loads it back from the registry and checks predictions against the local object.
The servable object carries the KB ids and texts (so the serving layer can return the matched answers).
Outputs : models/escalation_model.joblib (the servable object), reports/registry.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.model import build_deployable, make_pyfunc
from src.modeling import SPLITS, FeatureStore


def alias_version(client, name: str, alias: str):
    """Version string behind a registry alias, None if the alias is not set."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception:  # noqa: BLE001 - alias missing or aliases unsupported
        return None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    from src.baseline import git_sha, resolve_tracking_uri

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    seed, cfg, fcfg = params["seed"], params["train"], params["features"]
    rep = json.loads(Path(params["evaluate"]["metrics"]).read_text(encoding="utf-8"))
    champ = joblib.load(cfg["champion_model"])
    if abs(champ["threshold"] - rep["threshold"]) > 1e-5:
        raise SystemExit("register: champion and evaluate report disagree; re-run `dvc repro evaluate`")

    proc = Path(cfg["splits_dir"])
    splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLITS}
    store = FeatureStore(splits, pd.read_parquet(cfg["kb"]), Path(cfg["features_dir"]), seed,
                         top_k=cfg["retrieval"]["top_k"], loo_mask=cfg["retrieval"]["loo_mask"])
    spec = champ["spec"]
    embed = {}
    if spec["kind"] == "features":
        m = fcfg["embedding_models"][spec["model"]]
        embed = {"hf_id": m["hf_id"], "revision": str(m["revision"]), "query_prefix": m.get("query_prefix", ""),
                 "max_seq_length": int(fcfg["max_seq_length"])}
    validated = pd.read_parquet(fcfg["validated"], columns=["row_id", "response"])
    texts = dict(zip(validated["row_id"], validated["response"]))      # KB texts travel with the head
    model = build_deployable(champ, store, embed, cfg["retrieval"]["top_k"], texts=texts)
    mpath = Path(params["register"]["model"])
    mpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, mpath)

    example = splits["val"][["query"]].head(5)
    local = model.predict(example)
    name = cfg["registered_model"]
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow_experiment"])
    client = MlflowClient()
    with mlflow.start_run(run_id=rep["run_id"]):
        info = mlflow.pyfunc.log_model(artifact_path="model", python_model=make_pyfunc(),
                                       artifacts={"model": str(mpath)}, code_paths=["src"],
                                       signature=infer_signature(example, local), input_example=example,
                                       registered_model_name=name)
        version = getattr(info, "registered_model_version", None)
        if version is None:
            version = max(client.search_model_versions(f"run_id='{rep['run_id']}'"), key=lambda v: int(v.version)).version
    version = str(version)
    tags = {"data_version": rep["data_version"], "git_sha": git_sha(), "threshold": f"{rep['threshold']:.6f}",
            "model_kind": spec["kind"], "test_f1": f"{rep['test']['f1']:.4f}", "val_f1": f"{rep['val']['f1']:.4f}"}
    for k, v in tags.items():
        client.set_model_version_tag(name, version, k, v)
    stage = params["register"].get("stage", "Production")
    pending = alias_version(client, name, "challenger")        # a waiting challenger stays in Staging
    client.transition_model_version_stage(name, version, stage=stage, archive_existing_versions=True)
    for v in client.search_model_versions(f"name='{name}'"):
        if str(v.version) not in (version, pending) and v.current_stage in ("Staging", "Production"):
            client.transition_model_version_stage(name, v.version, stage="Archived")
    try:
        client.set_registered_model_alias(name, "champion", version)
    except Exception as exc:  # noqa: BLE001
        print(f"register: alias 'champion' not set ({exc}); stage {stage} is set", file=sys.stderr)

    loaded = mlflow.pyfunc.load_model(f"models:/{name}/{version}")     # round-trip from the registry
    if list(loaded.predict(example)) != list(local):
        raise SystemExit("register: registry copy predicts differently from the local model")
    out = {"registered_model": name, "version": version, "stage": stage, "run_id": rep["run_id"],
           "run_name": rep["run_name"], "tags": tags}
    Path(params["register"]["report"]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"register: {name} v{version} -> {stage}, round-trip OK ({rep['run_name']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())