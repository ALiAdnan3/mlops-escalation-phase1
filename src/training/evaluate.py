"""Stage `evaluate` (Member C, task C5): score the saved champion artifact on TEST once, and gate it.

The gate (non-zero exit stops `dvc repro`, and CI, before anything is registered or deployed):
  1. vs baseline run #0: test F1 must be higher and intent_hit_at_1 at least as high;
  2. vs the production benchmark (the current champion's metrics, `reports/production_benchmark.json`,
     copied from main by CI / the Makefile): no metric may drop by more than `tolerance`. Only applied
     when the benchmark was measured on the same test file (same md5), otherwise the comparison is
     meaningless and the check is reported as skipped.

Outputs: reports/candidate_metrics.json (DVC metrics), reports/comparison.md, reports/figures/*.png, and
test metrics + figures logged onto the champion's MLflow training run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.tracking import file_md5, setup_mlflow
from src.training.metrics import escalation_metrics, first_hit_ranks, recall_by_rule, retrieval_metrics
from src.training.model import EscalationModel

GATED_METRICS = ("f1", "pr_auc", "intent_hit_at_1")


def evaluate_model(model: EscalationModel, df: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    """Metrics for one split, plus the probabilities and decisions (for plots)."""
    out = model.score(df["query"].tolist())
    y, prob, pred = df["label_escalate"].to_numpy(), out["prob"], out["escalate"]
    in_kb = (df["label_rule"] != "R3").to_numpy()
    ranks = first_hit_ranks(model.kb_intents[out["order"][in_kb]], df["intent"].to_numpy()[in_kb])
    metrics = {**retrieval_metrics(ranks), **escalation_metrics(y, pred, prob),
               **recall_by_rule(df["label_rule"], pred)}
    return metrics, prob, pred


def run_gate(test: dict, baseline: dict, benchmark: dict | None, test_md5: str, tolerance: float) -> dict:
    checks = [
        {"check": "f1 > baseline", "passed": test["f1"] > baseline["f1"],
         "detail": f"{test['f1']:.4f} vs {baseline['f1']:.4f}"},
        {"check": "intent_hit_at_1 >= baseline", "passed": test["intent_hit_at_1"] >= baseline["intent_hit_at_1"],
         "detail": f"{test['intent_hit_at_1']:.4f} vs {baseline['intent_hit_at_1']:.4f}"},
    ]
    if benchmark is None:
        checks.append({"check": "vs production benchmark", "passed": True, "detail": "skipped: no benchmark file"})
    elif benchmark.get("test_md5") != test_md5:
        checks.append({"check": "vs production benchmark", "passed": True,
                       "detail": "skipped: benchmark was measured on a different test set"})
    else:
        for m in GATED_METRICS:
            ref = benchmark["test"][m]
            checks.append({"check": f"{m} >= benchmark - {tolerance}", "passed": test[m] >= ref - tolerance,
                           "detail": f"{test[m]:.4f} vs {ref:.4f} (v{benchmark.get('version', '?')})"})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def save_figures(y: np.ndarray, prob: np.ndarray, pred: np.ndarray, threshold: float, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")                       # headless (CI, Docker)
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "confusion_matrix.png", out_dir / "pr_curve.png"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["answer", "escalate"], ax=ax, colorbar=False)
    ax.set_title(f"Test confusion matrix (threshold {threshold:.3f})")
    fig.tight_layout(), fig.savefig(paths[0], dpi=120), plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    PrecisionRecallDisplay.from_predictions(y, prob, ax=ax, name="champion")
    ax.set_title("Test precision-recall")
    fig.tight_layout(), fig.savefig(paths[1], dpi=120), plt.close(fig)
    return paths


def comparison_table(baseline: dict, test: dict, benchmark: dict | None, gate: dict) -> str:
    keys = ["intent_hit_at_1", "intent_hit_at_5", "mrr", "precision", "recall", "f1", "pr_auc",
            "recall_R1", "recall_R2", "recall_R3"]
    bench = benchmark["test"] if benchmark else {}
    lines = ["# Candidate vs baseline (test split, scored once)", "",
             "| metric | baseline-bm25 | candidate | production benchmark |", "| --- | ---: | ---: | ---: |"]
    for k in keys:
        b = f"{bench[k]:.4f}" if k in bench else "-"
        lines.append(f"| {k} | {baseline.get(k, float('nan')):.4f} | {test[k]:.4f} | {b} |")
    lines += ["", f"**Gate: {'PASSED' if gate['passed'] else 'FAILED'}**", ""]
    lines += [f"- {'ok ' if c['passed'] else 'FAIL'} {c['check']}: {c['detail']}" for c in gate["checks"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    cfg, mcfg = params["evaluate"], params["mlflow"]
    processed = Path(cfg["splits_dir"])
    model = EscalationModel.load(cfg["model_dir"])
    val, test = (pd.read_parquet(processed / f"{s}.parquet") for s in ("val", "test"))

    val_m, _, _ = evaluate_model(model, val)
    test_m, prob, pred = evaluate_model(model, test)
    baseline = json.loads(Path(cfg["baseline_metrics"]).read_text(encoding="utf-8"))["test"]
    bench_path = Path(cfg["benchmark"])
    benchmark = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    test_md5 = file_md5(processed / "test.parquet")
    gate = run_gate(test_m, baseline, benchmark, test_md5, cfg["tolerance"])

    report = {"model_version": model.meta.get("model_version"), "run_id": model.meta.get("run_id"),
              "data_version": model.meta.get("data_version"), "test_md5": test_md5,
              "threshold": model.threshold, "top_k": model.top_k,
              "val": {k: round(v, 6) for k, v in val_m.items()},
              "test": {k: round(v, 6) for k, v in test_m.items()}, "gate": gate}
    Path(cfg["metrics"]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    Path(cfg["comparison"]).write_text(comparison_table(baseline, test_m, benchmark, gate), encoding="utf-8",
                                       newline="\n")
    figures = save_figures(test["label_escalate"].to_numpy(), prob, pred, model.threshold, Path(cfg["figures_dir"]))

    import mlflow
    setup_mlflow(mcfg["tracking_uri"], mcfg["experiment"])
    with mlflow.start_run(run_id=model.meta["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
        mlflow.set_tag("gate", "passed" if gate["passed"] else "failed")
        for p in [*figures, Path(cfg["comparison"]), Path(cfg["metrics"])]:
            mlflow.log_artifact(str(p), artifact_path="evaluation")

    print(Path(cfg["comparison"]).read_text(encoding="utf-8"))
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
