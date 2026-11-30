"""Stage `register` (Member C, task C6): put the gated champion in the MLflow Model Registry.

- logs the EscalationModel directory as a pyfunc (signature + input example) on its training run,
  registered as `escalation-model` (a new version every time);
- tags the version with data_version, git SHA and its test metrics;
- applies the champion/challenger policy (src/registry/promote.py): the first version, or one that is not worse
  than the current champion on the fixed test set, gets the alias `champion`; otherwise `challenger`;
- reloads `models:/escalation-model@<alias>` and predicts, to prove the registered artifact works;
- writes reports/registered_metrics.json, which becomes the production benchmark once committed to main.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from importlib.metadata import version as pkg_version
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature

from src.common.tracking import setup_mlflow
from src.registry import promote
from src.training.model import EscalationModel
from src.training.pyfunc import EscalationPyfunc, to_frame

EXAMPLE_QUERIES = ["i want to speak with a human agent", "how can i track my order"]
SERVE_PACKAGES = ["sentence-transformers", "torch", "scikit-learn", "pandas", "pyarrow", "numpy", "joblib"]


def log_and_register(model_dir: str, run_id: str, name: str) -> str:
    """Log the pyfunc on the training run and register it; returns the new version number."""
    model = EscalationModel.load(model_dir)
    example = pd.DataFrame({"query": EXAMPLE_QUERIES})
    signature = infer_signature(example, to_frame(model, EXAMPLE_QUERIES))
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            artifact_path="model", python_model=EscalationPyfunc(), artifacts={"model_dir": model_dir},
            code_paths=["src"], signature=signature, input_example=example,
            pip_requirements=[f"{p}=={pkg_version(p)}" for p in SERVE_PACKAGES],
            registered_model_name=name)
    return str(info.registered_model_version)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    cfg, mcfg = params["register"], params["mlflow"]
    cand = json.loads(Path(cfg["candidate_metrics"]).read_text(encoding="utf-8"))
    if not cand["gate"]["passed"]:                     # evaluate already exits 1; this is a second lock
        print("register: candidate failed the evaluation gate, not registering", file=sys.stderr)
        return 1

    uri = setup_mlflow(mcfg["tracking_uri"], mcfg["experiment"])
    client, name = mlflow.MlflowClient(), mcfg["registered_model"]
    version = log_and_register(cfg["model_dir"], cand["run_id"], name)
    for tag, k in (("data_version", "data_version"), ("testset_md5", "test_md5"), ("model_version", "model_version")):
        client.set_model_version_tag(name, version, tag, str(cand[k]))
    client.set_model_version_tag(name, version, "git_sha", EscalationModel.load(cfg["model_dir"]).meta["git_sha"])

    promoted, reasons = promote.consider(client, name, version, {"test": cand["test"]},
                                         params["evaluate"]["tolerance"])
    alias = promote.CHAMPION if promoted else promote.CHALLENGER

    # prove the registry copy loads and predicts
    loaded = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    preds = loaded.predict(pd.DataFrame({"query": EXAMPLE_QUERIES}))
    print(preds.to_string(index=False))

    report = {"registered_model": name, "version": version, "alias": alias, "aliases": promote.status(client, name),
              "promotion": reasons, "tracking_uri": uri, "run_id": cand["run_id"],
              "model_version": cand["model_version"], "data_version": cand["data_version"],
              "test_md5": cand["test_md5"], "threshold": cand["threshold"],
              "val": cand["val"], "test": cand["test"],
              # differs on every run; reproduce_check compares only the metric blocks
              "registered_at": datetime.now(UTC).isoformat(timespec="seconds")}
    Path(cfg["output"]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"register: {name} v{version} -> alias {alias} ({'; '.join(reasons)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
