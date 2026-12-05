"""Stage `evaluate` (Member C): score the train champion on TEST, once, and compare with the baselines.

Inputs  : models/champion.joblib + reports/champion.json (from `train`), cached features, splits.
Outputs : reports/registered_metrics.json   champion val + test metrics (DVC metrics)
          reports/comparison.csv / .md      baseline-bm25 | v1 tfidf (reports/v1_metrics.json) | champion
          reports/pr_curve_test.png, reports/confusion_matrix_test.png
          MLflow: test_* metrics + the files above, on the champion's run.
Test is read only here. The threshold comes from `train` (tuned on val); nothing is re-tuned.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.modeling import SPLITS, FeatureStore, predict_scores, score_split

COLS = ["precision", "recall", "f1", "pr_auc", "recall_R1", "recall_R2", "recall_R3"]


def comparison_table(rows: dict[str, dict]) -> pd.DataFrame:
    """rows: {model label: {'val': {...}, 'test': {...}}} -> one line per model and split."""
    out = []
    for label, r in rows.items():
        for split in ("val", "test"):
            if split in r:
                out.append({"model": label, "split": split, **{c: r[split].get(c) for c in COLS}})
    return pd.DataFrame(out)


def to_markdown(df: pd.DataFrame) -> str:
    fmt = df.copy()
    for c in COLS:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    head = "| " + " | ".join(fmt.columns) + " |\n|" + "---|" * len(fmt.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in fmt.itertuples(index=False)) + "\n"


def plots(y, proba, thr: float, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_curve

    p, r, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(r, p)
    pred = proba >= thr
    ax.scatter([(pred & (y == 1)).sum() / max((y == 1).sum(), 1)],
               [(pred & (y == 1)).sum() / max(pred.sum(), 1)], c="C3", zorder=3, label="chosen threshold")
    ax.set(xlabel="recall", ylabel="precision", title="PR curve, test", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left")
    f1 = out_dir / "pr_curve_test.png"
    fig.tight_layout()
    fig.savefig(f1, dpi=120)
    plt.close(fig)

    cm = confusion_matrix(y, pred.astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["keep", "escalate"], yticklabels=["keep", "escalate"],
           xlabel="predicted", ylabel="actual", title="Confusion, test")
    f2 = out_dir / "confusion_matrix_test.png"
    fig.tight_layout()
    fig.savefig(f2, dpi=120)
    plt.close(fig)
    return [f1, f2]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import mlflow
    from src.baseline import resolve_tracking_uri

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    seed, cfg = params["seed"], params["train"]
    ev = params["evaluate"]
    champ = joblib.load(cfg["champion_model"])
    rep = json.loads(Path(cfg["champion_report"]).read_text(encoding="utf-8"))
    thr = float(champ["threshold"])
    if abs(thr - rep["threshold"]) > 1e-5:
        raise SystemExit("evaluate: champion.joblib and champion.json disagree; re-run `dvc repro train`")

    proc = Path(cfg["splits_dir"])
    splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLITS}
    store = FeatureStore(splits, pd.read_parquet(cfg["kb"]), Path(cfg["features_dir"]), seed,
                         top_k=cfg["retrieval"]["top_k"], loo_mask=cfg["retrieval"]["loo_mask"])

    vm = score_split(splits["val"], predict_scores(champ, "val", store), thr)
    if abs(vm["f1"] - rep["val"]["f1"]) > 1e-4:
        raise SystemExit(f"evaluate: val F1 {vm['f1']:.4f} != train's {rep['val']['f1']:.4f}; stale cache?")
    proba = predict_scores(champ, "test", store)                      # the one and only test scoring
    tm = score_split(splits["test"], proba, thr)

    report = {"run_name": rep["run_name"], "run_id": rep["run_id"], "registered_model": cfg["registered_model"],
              "spec": rep["spec"], "data_version": rep["data_version"], "threshold": round(thr, 6),
              "val": {k: round(v, 6) for k, v in vm.items()}, "test": {k: round(v, 6) for k, v in tm.items()}}
    mpath = Path(ev["metrics"])
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    rows = {}
    for label, path in (("baseline-bm25", ev["baseline_metrics"]), ("v1 tfidf+logreg", ev["v1_metrics"])):
        if Path(path).exists():
            rows[label] = json.loads(Path(path).read_text(encoding="utf-8"))
        else:
            print(f"evaluate: {path} missing, left out of the comparison")
    rows[f"champion {rep['run_name']}"] = report
    table = comparison_table(rows)
    cpath = Path(ev["comparison_csv"])
    table.to_csv(cpath, index=False, lineterminator="\n")
    cpath.with_suffix(".md").write_text(to_markdown(table), encoding="utf-8", newline="\n")
    figs = plots(splits["test"]["label_escalate"].to_numpy(), proba, thr, mpath.parent)
    print(to_markdown(table))

    mlflow.set_tracking_uri(resolve_tracking_uri(cfg["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow_experiment"])
    with mlflow.start_run(run_id=rep["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in tm.items()})
        for f in (mpath, cpath, cpath.with_suffix(".md"), *figs):
            mlflow.log_artifact(str(f))
    print(f"evaluate: test f1 {tm['f1']:.4f} (val {vm['f1']:.4f}) logged to run {rep['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())