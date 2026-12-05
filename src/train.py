"""Stage `train` (Member C): sweep the candidate models, pick the champion on VAL. Test is not touched.

Candidates : src/modeling.candidate_specs(params.train): TF-IDF+LR text models and retrieval-feature
             models (cached embeddings -> top-k cosine features [+ query embedding] -> LR / HGB).
             One MLflow run per candidate, named v2-..., metrics logged as val_<metric>.
Selection  : best val F1 (threshold tuned on val only, same rule as the baseline's tau).
Outputs    : models/champion.joblib          {'spec', 'estimator', 'threshold'}  (DVC-cached)
             reports/champion.json           spec, threshold, val metrics, run id (DVC metrics)
             reports/sweep_results.csv       every candidate, sorted by val F1
             MLflow runs on DagsHub when DAGSHUB_USERNAME + DAGSHUB_TOKEN are set, else local sqlite.
The `evaluate` stage scores the champion on test once; `register` registers it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.modeling import (SPLITS, FeatureStore, best_threshold, build_pipeline,  # noqa: F401  (re-exported)
                          candidate_specs, fit_candidate, score_split, select_champion,
                          spec_name, spec_params)


def run_name(ngram_range, C) -> str:        # v1 naming, kept for tests/test_train.py
    return f"train-tfidf-lr-ng{ngram_range[0]}{ngram_range[1]}-C{C:g}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")   # mlflow prints an emoji; Windows pipes are cp1252
    import mlflow
    from src.baseline import data_version, git_sha, resolve_tracking_uri

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    seed, cfg = params["seed"], params["train"]
    proc, fdir = Path(cfg["splits_dir"]), Path(cfg["features_dir"])
    splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLITS}
    kb = pd.read_parquet(cfg["kb"])
    store = FeatureStore(splits, kb, fdir, seed, top_k=cfg["retrieval"]["top_k"],
                         loo_mask=cfg["retrieval"]["loo_mask"])

    dv = data_version([proc / f"{s}.parquet" for s in (*SPLITS, "kb")] + [fdir / "meta.json"])
    sha = git_sha()
    uri = resolve_tracking_uri(cfg["tracking_uri"])
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["mlflow_experiment"])
    specs = candidate_specs(cfg)
    print(f"train: {len(specs)} candidates, logging to {uri}")

    results, rows = [], []
    for i, spec in enumerate(specs, 1):
        res = fit_candidate(spec, cfg, seed, store)
        champ, vm = res["champion"], res["val_metrics"]
        name = spec_name(spec)
        p = {**spec_params(spec), "class_weight": cfg["class_weight"], "seed": seed,
             "threshold": round(champ["threshold"], 6), "n_features": res["n_features"],
             "data_version": dv}
        if spec["kind"] == "features":
            p.update({"top_k": cfg["retrieval"]["top_k"], "loo_mask": cfg["retrieval"]["loo_mask"],
                      "kb_entries": store.kb_size(spec["model"], spec["kb"])})
        else:
            p.update({"min_df": cfg["tfidf"]["min_df"], "max_features": cfg["tfidf"]["max_features"]})
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(p)
            mlflow.set_tags({"git_sha": sha, "data_version": dv, "stage": "train",
                             "train_version": "v2", "owner": "member-C"})
            mlflow.log_metrics({f"val_{k}": v for k, v in vm.items()})
        res["run_id"], res["name"] = run.info.run_id, name
        results.append(res)
        rows.append({"run_name": name, "kind": spec["kind"], **{k: p[k] for k in ("model", "threshold")},
                     "n_features": res["n_features"], **{f"val_{k}": round(v, 6) for k, v in vm.items()}})
        print(f"train: [{i}/{len(specs)}] {name}  val_f1={vm['f1']:.4f}  pr_auc={vm['pr_auc']:.4f}")

    # ---- champion: val only; test is scored later, once, by `evaluate`
    best = results[select_champion(results)]
    champ, vm = best["champion"], best["val_metrics"]
    mpath, cpath, spath = Path(cfg["champion_model"]), Path(cfg["champion_report"]), Path(cfg["sweep_csv"])
    for pth in (mpath, cpath, spath):
        pth.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champ, mpath)
    report = {"run_name": best["name"], "run_id": best["run_id"], "spec": champ["spec"],
              "threshold": round(champ["threshold"], 6), "n_features": best["n_features"],
              "n_candidates": len(specs), "selection": "val f1, threshold tuned on val",
              "data_version": dv, "git_sha": sha,
              "val": {k: round(v, 6) for k, v in vm.items()}}
    cpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(rows).sort_values("val_f1", ascending=False, kind="stable").to_csv(
        spath, index=False, lineterminator="\n")
    print(json.dumps(report, indent=2))

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("champion", "true")
        mlflow.log_artifact(str(cpath))
        mlflow.log_artifact(str(spath))
    print(f"train: champion {best['name']} (val f1 {vm['f1']:.4f}) -> {mpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())