"""The registered model (Member C): a text pipeline plus the decision threshold tuned on val.

Lives in its own module (not in train.py) so pickles reference `src.model.EscalationModel`
instead of `__main__`, and `mlflow.pyfunc.load_model` works from any process that can import `src`.

Input : a pandas DataFrame with a `query` column (or a list / Series of query strings)
Output: predict() -> 0/1 (1 = escalate to a human); predict_proba() -> P(escalate)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class EscalationModel:
    def __init__(self, pipeline, threshold: float = 0.5):
        self.pipeline = pipeline
        self.threshold = float(threshold)

    @staticmethod
    def _texts(X) -> pd.Series:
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
    """

    def __init__(self, classifier, threshold, kb_emb, kb_intents, embed: dict, feature_set: str, top_k: int):
        self.classifier, self.threshold = classifier, float(threshold)
        self.kb_emb, self.kb_intents = np.asarray(kb_emb, dtype=np.float32), np.asarray(kb_intents)
        self.embed, self.feature_set, self.top_k = dict(embed), feature_set, int(top_k)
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
        from src.features import length_features, retrieval_features
        texts = EscalationModel._texts(X)
        emb = self._embed(list(texts)) if emb is None else emb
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


def build_deployable(champion: dict, store, embed_cfg: dict, top_k: int):
    """The servable object for a champion dict {'spec','estimator','threshold'} from `train`."""
    from src.modeling import kb_selection
    spec, est, thr = champion["spec"], champion["estimator"], champion["threshold"]
    if spec["kind"] == "tfidf":
        return EscalationModel(est, thr)
    d = store._load(spec["model"])
    pool = d["pool_table"].reset_index(drop=True)
    keep = kb_selection(pool, spec["kb"], store.kb["row_id"], store.seed)
    return RetrievalEscalationModel(est, thr, d["pool"][keep], pool["intent"].to_numpy()[keep], embed_cfg,
                                    spec["feature_set"], top_k)