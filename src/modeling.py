"""Model building blocks for `train` / `evaluate` (Member C). No MLflow, no torch: pure sklearn + numpy.

Candidates (one MLflow run each), enumerated from params `train`:
  tfidf     TF-IDF word n-grams of the query -> logistic regression (text only; the v1 model)
  features  retrieval features of the query against a KB, built from cached embeddings
            (src.features), optionally + the query embedding itself -> logreg or gradient boosting

Leakage rules
  * KB = train responses only. For a TRAIN query, every KB entry from the same near-duplicate group
    (`group_id`) is masked (`loo_mask: group`), so train features see the same "no sibling in the KB"
    situation val/test queries are in. `loo_mask: row` masks only the query's own response.
  * the decision threshold is tuned on VAL only (centre of the F1 plateau, see best_threshold); selection
    is by val F1; TEST is never touched here.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import length_features, load_features, retrieval_features
from src.metrics import escalation_metrics, recall_by_rule
from src.split import normalise

SPLITS = ("train", "val", "test")
FEATURE_SETS = ("retr", "retr+emb")


# ------------------------------------------------------------------ scoring
def best_threshold(y_true, y_score, tol: float = 0.002) -> float:
    """Centre of the plateau around the F1 maximum on the given (val) data.

    F1(c) is piecewise constant in the cut-off c: for c in (t[i-1], t[i]] the predictions equal those of
    candidate threshold t[i]. Take the contiguous run of candidates around the argmax whose F1 is within
    `tol` of the maximum; every c in (t[lo-1], t[hi]] gives such an F1. Return the middle of that
    interval. The raw argmax sits on a plateau edge and moves when embeddings change in their last
    float bits (Docker vs local); the centre does not. Deterministic.
    """
    p, r, t = precision_recall_curve(y_true, y_score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    best = int(np.argmax(f1))                    # first maximum
    ok = f1 >= f1[best] - tol
    lo = hi = best
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(f1) - 1 and ok[hi + 1]:
        hi += 1
    lower = float(t[lo - 1]) if lo > 0 else min(float(t[0]), 0.0)
    return float((lower + float(t[hi])) / 2)


def score_split(df: pd.DataFrame, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {**escalation_metrics(df["label_escalate"].to_numpy(), pred, proba),
            **recall_by_rule(df["label_rule"], pred)}


# ------------------------------------------------------------------ estimators
def build_pipeline(cfg: dict, ngram_range, C: float, seed: int) -> Pipeline:
    """Text model. `cfg` needs min_df, max_features, class_weight."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalise, ngram_range=tuple(ngram_range),
                                  min_df=cfg["min_df"], max_features=cfg["max_features"],
                                  sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, class_weight=cfg["class_weight"], max_iter=1000,
                                   random_state=seed)),
    ])


def make_classifier(clf_cfg: dict, class_weight, seed: int):
    kind = clf_cfg["type"]
    if kind == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=float(clf_cfg["C"]), class_weight=class_weight,
                                                    max_iter=2000, random_state=seed))])
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=int(clf_cfg.get("max_iter", 200)), learning_rate=float(clf_cfg.get("learning_rate", 0.1)),
            max_leaf_nodes=int(clf_cfg["max_leaf_nodes"]), class_weight=class_weight,
            early_stopping=False, random_state=seed)
    raise ValueError(f"unknown classifier type {kind!r} (logreg | hgb)")


def clf_name(clf_cfg: dict) -> str:
    if clf_cfg["type"] == "logreg":
        return f"logreg-C{float(clf_cfg['C']):g}"
    return f"hgb-leaf{int(clf_cfg['max_leaf_nodes'])}"


# ------------------------------------------------------------------ candidates
def candidate_specs(cfg: dict) -> list[dict]:
    """Every model configuration in params `train`, in a fixed order (text first)."""
    specs = [{"kind": "tfidf", "ngram_range": list(ng), "C": float(C)}
             for ng in cfg["tfidf"]["ngram_range"] for C in cfg["tfidf"]["C"]]
    r = cfg["retrieval"]
    for model in r["models"]:
        for kb in r["kb"]:
            for fs in r["feature_sets"]:
                if fs not in FEATURE_SETS:
                    raise ValueError(f"feature_set {fs!r} not in {FEATURE_SETS}")
                for clf in cfg["classifiers"]:
                    specs.append({"kind": "features", "model": model, "kb": kb, "feature_set": fs,
                                  "clf": dict(clf)})
    return specs


def spec_name(spec: dict) -> str:
    if spec["kind"] == "tfidf":
        ng = spec["ngram_range"]
        return f"v2-tfidf-lr-ng{ng[0]}{ng[1]}-C{spec['C']:g}"
    return f"v2-{spec['model']}-{spec['feature_set']}-{clf_name(spec['clf'])}-kb{spec['kb']}"


def spec_params(spec: dict) -> dict:
    """Flat, MLflow-loggable view of a spec."""
    if spec["kind"] == "tfidf":
        return {"model": "tfidf+logreg", "ngram_range": str(tuple(spec["ngram_range"])), "C": spec["C"]}
    out = {"model": f"{spec['model']}+{spec['clf']['type']}", "embedding_model": spec["model"],
           "kb": str(spec["kb"]), "feature_set": spec["feature_set"], "classifier": clf_name(spec["clf"])}
    out.update({f"clf_{k}": v for k, v in spec["clf"].items() if k != "type"})
    return out


# ------------------------------------------------------------------ features for the model
def kb_selection(pool: pd.DataFrame, kb_spec, kb_row_ids, seed: int) -> np.ndarray:
    """Boolean mask over the pool. 'kb' = exactly kb.parquet; int n = seeded sample of <= n per intent."""
    if kb_spec == "kb":
        return pool["row_id"].isin(set(kb_row_ids)).to_numpy()
    n = int(kb_spec)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(pool), dtype=bool)
    for _, idx in pool.groupby("intent").indices.items():          # intents in sorted order
        idx = np.sort(idx)
        if len(idx) > n:
            idx = np.sort(rng.permutation(idx)[:n])
        keep[idx] = True
    return keep


class FeatureStore:
    """Feature matrices for (embedding model, KB, feature set, split), computed on demand and cached.

    splits: {'train','val','test'} DataFrames (row_id, query, group_id, ...), kb: kb.parquet DataFrame,
    loader(model) -> dict like src.features.load_features (injectable for tests).
    """

    def __init__(self, splits: dict[str, pd.DataFrame], kb: pd.DataFrame, features_dir, seed: int,
                 top_k: int = 5, loo_mask: str = "group", loader: Callable[[str], dict] | None = None):
        if loo_mask not in ("group", "row"):
            raise ValueError("loo_mask must be 'group' or 'row'")
        self.splits, self.kb, self.seed, self.top_k, self.loo_mask = splits, kb, seed, top_k, loo_mask
        self._loader = loader or (lambda m: load_features(features_dir, m))
        self._data: dict[str, dict] = {}
        self._retr: dict[tuple, tuple] = {}
        train = splits["train"]
        self._row_to_group = dict(zip(train["row_id"], pd.factorize(train["group_id"])[0]))

    def _load(self, model: str) -> dict:
        if model not in self._data:
            d = self._loader(model)
            for s in SPLITS:
                if len(d[s]) != len(self.splits[s]):
                    raise SystemExit(f"modeling: cached embeddings for {model}/{s} have {len(d[s])} rows, "
                                     f"splits have {len(self.splits[s])}; re-run `dvc repro features`")
            self._data[model] = d
        return self._data[model]

    def _ids(self, pool: pd.DataFrame, split: str):
        """(kb ids, query ids) used for the leave-out mask; val/test queries get -1 (never matches)."""
        n = len(self.splits[split])
        if self.loo_mask == "row":
            kb_ids = pool["row_id"].to_numpy()
            q = self.splits[split]["row_id"].to_numpy() if split == "train" else np.full(n, -1)
        else:
            kb_ids = pool["row_id"].map(self._row_to_group).to_numpy()
            q = (self.splits[split]["row_id"].map(self._row_to_group).to_numpy()
                 if split == "train" else np.full(n, -1))
        return kb_ids, q

    def retrieval(self, model: str, kb_spec, split: str) -> tuple[np.ndarray, list[str]]:
        key = (model, str(kb_spec), split)
        if key not in self._retr:
            d = self._load(model)
            pool = d["pool_table"].reset_index(drop=True)
            keep = kb_selection(pool, kb_spec, self.kb["row_id"], self.seed)
            kb_ids, q_ids = self._ids(pool, split)
            self._retr[key] = retrieval_features(d[split], d["pool"][keep], pool["intent"].to_numpy()[keep],
                                                 kb_ids[keep], q_ids, k=self.top_k)
        return self._retr[key]

    def kb_size(self, model: str, kb_spec) -> int:
        pool = self._load(model)["pool_table"].reset_index(drop=True)
        return int(kb_selection(pool, kb_spec, self.kb["row_id"], self.seed).sum())

    def matrix(self, spec: dict, split: str) -> tuple[np.ndarray, list[str]]:
        X, names = self.retrieval(spec["model"], spec["kb"], split)
        L, lnames = length_features(self.splits[split]["query"])
        parts, cols = [X, L], names + lnames
        if spec["feature_set"] == "retr+emb":
            emb = self._load(spec["model"])[split]
            parts.append(emb)
            cols = cols + [f"emb_{i}" for i in range(emb.shape[1])]
        return np.hstack(parts).astype(np.float32), cols


# ------------------------------------------------------------------ fit / score a candidate
def predict_scores(champion: dict, split: str, store: FeatureStore | None = None) -> np.ndarray:
    """P(escalate) for a whole split. champion = {'spec', 'estimator', 'threshold'}."""
    spec, est = champion["spec"], champion["estimator"]
    if spec["kind"] == "tfidf":
        return est.predict_proba(store.splits[split]["query"])[:, 1]
    return est.predict_proba(store.matrix(spec, split)[0])[:, 1]


def fit_candidate(spec: dict, cfg: dict, seed: int, store: FeatureStore) -> dict:
    """Fit on train, tune the threshold on val. Returns the champion-shaped dict + val metrics."""
    train, val = store.splits["train"], store.splits["val"]
    y_train, y_val = train["label_escalate"].to_numpy(), val["label_escalate"].to_numpy()
    if spec["kind"] == "tfidf":
        est = build_pipeline({**cfg["tfidf"], "class_weight": cfg["class_weight"]},
                             spec["ngram_range"], spec["C"], seed).fit(train["query"], y_train)
        n_features = len(est.named_steps["tfidf"].vocabulary_)
    else:
        X_train, _ = store.matrix(spec, "train")
        est = make_classifier(spec["clf"], cfg["class_weight"], seed).fit(X_train, y_train)
        n_features = X_train.shape[1]
    champ = {"spec": spec, "estimator": est, "threshold": 0.5}
    proba = predict_scores(champ, "val", store)
    thr = best_threshold(y_val, proba, cfg.get("threshold_tol", 0.002))
    champ["threshold"] = thr
    return {"champion": champ, "val_metrics": score_split(val, proba, thr), "n_features": n_features}


def select_champion(results: list[dict]) -> int:
    """Index of the best val F1; ties -> higher val PR-AUC, then the earlier (simpler, text-first) spec."""
    def key(i):
        m = results[i]["val_metrics"]
        return (m["f1"], m.get("pr_auc", 0.0), -i)
    return max(range(len(results)), key=key)