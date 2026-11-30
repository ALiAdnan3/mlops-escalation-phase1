"""Seed an empty registry with the pipeline's champion (one-shot service in docker compose).

A fresh deployment starts with an empty MLflow server; the API follows `escalation-model@champion`, so
something has to register version 1. This registers the baked-in models/champion with the metrics from
reports/candidate_metrics.json and gives it the champion alias. Idempotent: does nothing if a champion
already exists (restarts and redeploys keep the registry's history).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlflow
import yaml

from src.common.tracking import setup_mlflow
from src.registry import promote
from src.registry.register import log_and_register


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    mcfg, model_dir = params["mlflow"], params["register"]["model_dir"]
    for attempt in range(30):                  # the MLflow server may still be starting
        try:
            setup_mlflow(mcfg["tracking_uri"], mcfg["experiment"])
            break
        except Exception as e:
            print(f"bootstrap: waiting for MLflow ({e.__class__.__name__}), attempt {attempt + 1}")
            time.sleep(2)
    client, name = mlflow.MlflowClient(), mcfg["registered_model"]
    if promote.get_alias(client, name, promote.CHAMPION) is not None:
        print(f"bootstrap: {name} already has a champion: {promote.status(client, name)}")
        return 0

    cand = json.loads(Path(params["register"]["candidate_metrics"]).read_text(encoding="utf-8"))
    with mlflow.start_run(run_name="bootstrap-champion") as run:
        mlflow.log_metrics({f"test_{k}": v for k, v in cand["test"].items()})
        mlflow.set_tags({"stage": "bootstrap", "model_version": cand["model_version"],
                         "data_version": cand["data_version"], "source_run_id": cand["run_id"]})
    version = log_and_register(model_dir, run.info.run_id, name)
    for k, v in promote.metrics_to_tags({"test": cand["test"]}).items():
        client.set_model_version_tag(name, version, k, v)
    promote.promote(client, name, version)
    print(f"bootstrap: registered {name} v{version} as champion")
    return 0


if __name__ == "__main__":
    sys.exit(main())
