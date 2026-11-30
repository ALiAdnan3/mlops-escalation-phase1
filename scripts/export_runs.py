"""Export every MLflow run of the experiment to CSV (evidence pack backup for screenshots)."""
from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.tracking import setup_mlflow  # noqa: E402  (needs the repo root on sys.path first)


def main() -> int:
    cfg = yaml.safe_load(open("params.yaml", encoding="utf-8"))["mlflow"]
    uri = setup_mlflow(cfg["tracking_uri"], cfg["experiment"])
    runs = mlflow.search_runs(experiment_names=[cfg["experiment"]], order_by=["start_time ASC"])
    keep = [c for c in runs.columns if c.startswith(("metrics.", "tags.mlflow.runName", "tags.git_sha",
                                                     "tags.data_version", "params.run.", "params.threshold"))]
    out = Path("docs/submission/mlflow_runs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    runs[["run_id", "start_time", "status", *keep]].to_csv(out, index=False)
    print(f"export_runs: {len(runs)} runs from {uri} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
