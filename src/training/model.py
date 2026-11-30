"""EscalationModel: the deployable unit (embedder + KB + classifier + threshold).

train.py builds it, evaluate.py scores the *saved* artifact (so the metrics belong to exactly what gets
served), register.py wraps the directory as an MLflow pyfunc, and the API loads it. One class, one code
path for features, so train/serve skew can't creep in.

Artifact layout (a directory):
  config.json          embedding spec, top_k, threshold, classifier name/params, provenance
  classifier.joblib    fitted scikit-learn estimator
  kb.parquet           kb_id, intent, text
  kb_embeddings.npy    normalised KB embeddings (n_kb x dim)
  embedder/            saved sentence-transformers model, so serving works offline
joblib is pickle underneath: only load artifacts produced by this pipeline (our DVC remote / registry).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.training.features import SCALAR_FEATURES, Embedder, EmbeddingSpec, build_features, rank_kb, similarity

MAX_EXPLAIN_WORDS = 40      # occlusion costs one embedding per word; Bitext queries are ~10 words


class EscalationModel:
    def __init__(self, embedder: Embedder, kb: pd.DataFrame, kb_emb: np.ndarray, classifier,
                 threshold: float, top_k: int, meta: dict | None = None):
        self.embedder = embedder
        self.kb = kb.reset_index(drop=True)
        self.kb_intents = self.kb["intent"].to_numpy()
        self.kb_emb = kb_emb
        self.classifier = classifier
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.meta = meta or {}

    # ------------------------------------------------------------------ scoring
    def score(self, queries: list[str]) -> dict[str, np.ndarray]:
        q_emb = self.embedder.encode(list(queries), is_query=True)
        scores = similarity(q_emb, self.kb_emb)
        order = rank_kb(scores)
        X = build_features(q_emb, scores, order, self.kb_intents, queries, self.top_k)
        prob = self.classifier.predict_proba(X)[:, 1]
        return {"prob": prob, "escalate": (prob >= self.threshold).astype(int), "order": order,
                "scores": scores, "features": X[:, :len(SCALAR_FEATURES)]}

    def predict(self, queries: list[str], n_matches: int = 3) -> list[dict]:
        """API-shaped output: decision, probability and the best KB answers for each query."""
        out = self.score(queries)
        results = []
        for i in range(len(queries)):
            top = out["order"][i, :n_matches]
            results.append({
                "escalate": bool(out["escalate"][i]),
                "probability": float(out["prob"][i]),
                "threshold": self.threshold,
                "features": dict(zip(SCALAR_FEATURES, map(float, out["features"][i]), strict=True)),
                "top_matches": [{"kb_id": int(self.kb.at[j, "kb_id"]), "intent": str(self.kb_intents[j]),
                                 "score": float(out["scores"][i, j]), "text": str(self.kb.at[j, "text"])}
                                for j in top],
            })
        return results

    def explain(self, query: str) -> list[dict]:
        """Word-level occlusion: remove each word, re-score, report how much the escalation probability
        drops. Positive = the word pushes towards escalation. Model-agnostic and readable for end users,
        unlike SHAP over 384 embedding dimensions."""
        words = query.split()[:MAX_EXPLAIN_WORDS]
        if len(words) < 2:
            return [{"word": w, "contribution": 0.0} for w in words]
        variants = [query] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        prob = self.score(variants)["prob"]
        return [{"word": w, "contribution": float(prob[0] - prob[i + 1])} for i, w in enumerate(words)]

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path, save_embedder: bool = True) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        spec = self.embedder.spec
        config = {"embedding": {"name": spec.name, "revision": spec.revision, "query_prefix": spec.query_prefix},
                  "top_k": self.top_k, "threshold": self.threshold, **self.meta}
        (path / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
        joblib.dump(self.classifier, path / "classifier.joblib")
        self.kb[["kb_id", "intent", "text"]].to_parquet(path / "kb.parquet", index=False)
        np.save(path / "kb_embeddings.npy", self.kb_emb)
        if save_embedder:
            self.embedder.save(path / "embedder")

    @classmethod
    def load(cls, path: str | Path) -> EscalationModel:
        path = Path(path)
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        spec = EmbeddingSpec.from_params(config.pop("embedding"))
        local = path / "embedder"
        embedder = Embedder(spec, local_dir=local if local.exists() else None)
        threshold, top_k = config.pop("threshold"), config.pop("top_k")
        return cls(embedder, pd.read_parquet(path / "kb.parquet"), np.load(path / "kb_embeddings.npy"),
                   joblib.load(path / "classifier.joblib"), threshold, top_k, meta=config)

    @property
    def version_info(self) -> dict:
        keys = ("model_version", "data_version", "git_sha", "run_id", "classifier")
        return {k: self.meta.get(k) for k in keys}
