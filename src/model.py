"""The registered model (Member C): a text pipeline plus the decision threshold tuned on val.

Lives in its own module (not in train.py) so pickles reference `src.model.EscalationModel`
instead of `__main__`, and `mlflow.pyfunc.load_model` works from any process that can import `src`.

Input : a pandas DataFrame with a `query` column (or a list / Series of query strings)
Output: predict() -> 0/1 (1 = escalate to a human); predict_proba() -> P(escalate)
"""
from __future__ import annotations

import numpy as np


def _query_list(X) -> list[str]:
    """DataFrame with a `query` column, Series or list -> list[str]. No pandas import."""
    if hasattr(X, "columns"):
        return [str(x) for x in X["query"]]
    return [str(x) for x in X]


class EscalationModel:
    def __init__(self, pipeline, threshold: float = 0.5):
        self.pipeline = pipeline
        self.threshold = float(threshold)

    @staticmethod
    def _texts(X):
        import pandas as pd
        if isinstance(X, pd.DataFrame):
            return X["query"].astype(str)
        return pd.Series(list(X), dtype=str)

    def predict_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(self._texts(X))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


# ------------------------------------------------------------------ retrieval-feature model (raw query in)
class RetrievalEscalationModel:
    """Raw query -> embedding -> retrieval features against the KB -> classifier -> threshold.

    Holds everything needed at serving time (KB embeddings + intents, classifier, threshold); the
    SentenceTransformer is loaded lazily from the pinned hf_id + revision and is not pickled.

    kb_ids / kb_texts (aligned with kb_emb rows) let the serving layer return the matched KB entries;
    heads pickled before they existed lack them (top_matches then raises). This module imports numpy only
    at top level, so the serving bundle does not need pandas, yaml or torch to unpickle and run it.
    """

    def __init__(self, classifier, threshold, kb_emb, kb_intents, embed: dict, feature_set: str, top_k: int,
                 kb_ids=None, kb_texts=None):
        self.classifier, self.threshold = classifier, float(threshold)
        self.kb_emb, self.kb_intents = np.asarray(kb_emb, dtype=np.float32), np.asarray(kb_intents)
        self.embed, self.feature_set, self.top_k = dict(embed), feature_set, int(top_k)
        self.kb_ids = None if kb_ids is None else np.asarray(kb_ids).astype(str)
        self.kb_texts = None if kb_texts is None else [str(t) for t in kb_texts]
        for name, v in (("kb_ids", self.kb_ids), ("kb_texts", self.kb_texts)):
            if v is not None and len(v) != len(self.kb_intents):
                raise ValueError(f"{name} has {len(v)} entries, the KB has {len(self.kb_intents)}")
        self._encoder = None

    def __getstate__(self):
        return {**self.__dict__, "_encoder": None}

    def _embed(self, texts: list[str]) -> np.ndarray:
        from src.features import encode
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.embed["hf_id"], revision=self.embed["revision"], device="cpu")
            self._encoder.max_seq_length = int(self.embed["max_seq_length"])
        return encode(self._encoder, texts, self.embed.get("query_prefix", ""), 64)

    def features(self, X, emb: np.ndarray | None = None) -> np.ndarray:
        from src.retrieval import length_features, retrieval_features
        texts = _query_list(X)
        emb = self._embed(texts) if emb is None else np.atleast_2d(np.asarray(emb, dtype=np.float32))
        n = len(texts)
        R, _ = retrieval_features(emb, self.kb_emb, self.kb_intents, np.arange(len(self.kb_intents)),
                                  np.full(n, -1), k=self.top_k)      # serving: nothing to mask
        parts = [R, length_features(texts)[0]]
        if self.feature_set == "retr+emb":
            parts.append(emb)
        return np.hstack(parts).astype(np.float32)

    def predict_proba(self, X, emb: np.ndarray | None = None) -> np.ndarray:
        return self.classifier.predict_proba(self.features(X, emb))

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    # ---- serving API (embeddings in, no encoder needed) --------------------------------------
    def top_matches(self, emb: np.ndarray, n: int = 3) -> list[list[dict]]:
        """Top-n KB entries by cosine per query embedding (L2-normalised): [{kb_id, intent, text, score}]."""
        ids, texts = getattr(self, "kb_ids", None), getattr(self, "kb_texts", None)
        if ids is None or texts is None:
            raise ValueError("this head carries no KB ids/texts; re-register it (`dvc repro register`)")
        emb = np.atleast_2d(np.asarray(emb, dtype=np.float32))
        sims = emb @ self.kb_emb.T
        top = np.argsort(-sims, axis=1, kind="stable")[:, :max(1, min(n, sims.shape[1]))]
        return [[{"kb_id": str(ids[j]), "intent": str(self.kb_intents[j]), "text": texts[j],
                  "score": round(float(sims[i, j]), 4)} for j in row] for i, row in enumerate(top)]

    def score_batch(self, queries, emb: np.ndarray) -> list[dict]:
        """The /predict fields (without query, latency and model info) for each query + its embedding."""
        emb = np.atleast_2d(np.asarray(emb, dtype=np.float32))
        proba = self.predict_proba(queries, emb)[:, 1]
        out = []
        for p, m in zip(proba, self.top_matches(emb)):
            out.append({"escalate": bool(p >= self.threshold), "probability": round(float(p), 4),
                        "threshold": round(self.threshold, 6), "intent": m[0]["intent"],
                        "intent_confidence": m[0]["score"], "matches": m})
        return out


def make_pyfunc():
    """mlflow.pyfunc wrapper around a joblib'd EscalationModel / RetrievalEscalationModel."""
    import mlflow.pyfunc

    class EscalationPyfunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            import joblib
            self.model = joblib.load(context.artifacts["model"])

        def predict(self, context, model_input, params=None):
            return self.model.predict(model_input)

    return EscalationPyfunc()


def build_deployable(champion: dict, store, embed_cfg: dict, top_k: int, texts: dict | None = None):
    """The servable object for a champion dict {'spec','estimator','threshold'} from `train`.

    texts: {row_id: response text} (validated.parquet); when given, the head also carries the KB texts.
    Texts of the entries that are also in kb.parquet are checked against it.
    """
    from src.modeling import kb_selection
    spec, est, thr = champion["spec"], champion["estimator"], champion["threshold"]
    if spec["kind"] == "tfidf":
        return EscalationModel(est, thr)
    d = store._load(spec["model"])
    pool = d["pool_table"].reset_index(drop=True)
    keep = kb_selection(pool, spec["kb"], store.kb["row_id"], store.seed)
    row_ids = pool["row_id"].to_numpy()[keep]
    kb_texts = None
    if texts is not None:
        missing = [r for r in row_ids if r not in texts]
        if missing:
            raise SystemExit(f"build_deployable: {len(missing)} KB rows have no text (e.g. row_id {missing[0]})")
        kb_texts = [texts[r] for r in row_ids]
        ref = dict(zip(store.kb["row_id"], store.kb["text"]))
        bad = [r for r, t in zip(row_ids, kb_texts) if r in ref and str(ref[r]).strip() != str(t).strip()]
        if bad:
            raise SystemExit(f"build_deployable: {len(bad)} KB texts differ from kb.parquet (e.g. row_id {bad[0]}); "
                             "the text source is not the one build_kb used")
    return RetrievalEscalationModel(est, thr, d["pool"][keep], pool["intent"].to_numpy()[keep], embed_cfg,
                                    spec["feature_set"], top_k, kb_ids=pool["kb_id"].to_numpy()[keep],
                                    kb_texts=kb_texts)