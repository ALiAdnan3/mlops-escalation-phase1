"""Retrieval + query features for the escalation classifier (Member C, task C3).

Dense retrieval: queries and KB answers are embedded with a sentence-transformers model (pinned to an HF
commit), L2-normalised, so cosine similarity is a dot product. With a 1,200-entry KB an exact numpy top-k
is sub-millisecond; a vector DB would only add moving parts.

Features per query (the work-division doc, section 2):
  top1, gap12 (top1 - top2), mean_topk, topk_intent_agreement (share of the top-k answers whose intent
  equals the top-1's), query_len (words), then the query embedding itself.
Retrieval scores alone can't flag R1/R2 queries (a complaint still retrieves a fine answer), which is
why the embedding is part of the feature vector.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCALAR_FEATURES = ["top1", "gap12", "mean_topk", "topk_intent_agreement", "query_len"]


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    revision: str
    query_prefix: str = ""          # bge models expect an instruction prefix on queries, not on passages

    @classmethod
    def from_params(cls, cfg: dict) -> EmbeddingSpec:
        return cls(cfg["name"], cfg["revision"], cfg.get("query_prefix", ""))


class Embedder:
    """sentence-transformers wrapper with an on-disk cache keyed by (model, revision, texts).

    The cache matters for the sweep: two embedders x ~28k texts would otherwise be re-encoded for every
    classifier config. `local_dir` points at a saved copy of the model (inside a model artifact), so
    serving never needs the Hugging Face Hub.

    Device: EMBED_DEVICE=cpu (default) | cuda | auto. CPU is the default because the committed metrics
    were produced on CPU and GPU kernels give slightly different floats; GPU is for fast experiments
    and retraining (decision D56). GPU embeddings get their own cache key, so they never mix with CPU ones.
    """

    def __init__(self, spec: EmbeddingSpec, cache_dir: str | Path | None = None, batch_size: int = 128,
                 local_dir: str | Path | None = None):
        self.spec = spec
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self.local_dir = local_dir
        self.device = resolve_device()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if self.local_dir:
                self._model = SentenceTransformer(str(self.local_dir), device=self.device)
            else:
                self._model = SentenceTransformer(self.spec.name, revision=self.spec.revision, device=self.device)
        return self._model

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        texts = [(self.spec.query_prefix + t) if is_query else t for t in texts]
        path = self._cache_path(texts)
        if path is not None and path.exists():
            return np.load(path)
        emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb

    def save(self, path: str | Path) -> None:
        self.model.save(str(path))

    def _cache_path(self, texts: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        h = hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]
        model_key = f"{self.spec.name.replace('/', '__')}@{self.spec.revision[:10]}"
        if self.device != "cpu":                 # CPU keeps the original key, so existing caches stay valid
            model_key += f"-{self.device}"
        return self.cache_dir / model_key / f"{h}.npy"


def resolve_device() -> str:
    want = os.environ.get("EMBED_DEVICE", "cpu").lower()
    if want == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if want == "cuda":
        raise RuntimeError("EMBED_DEVICE=cuda but no CUDA device/torch build is available")
    return "cpu"                                  # auto without a GPU


def similarity(query_emb: np.ndarray, kb_emb: np.ndarray) -> np.ndarray:
    """(n_queries, n_kb) cosine similarities; both inputs are already L2-normalised."""
    return query_emb @ kb_emb.T


def rank_kb(scores: np.ndarray) -> np.ndarray:
    """KB indices best-first per query; stable sort so ties go to the lower kb index (deterministic)."""
    return np.argsort(-scores, axis=1, kind="stable")


def query_length(queries) -> np.ndarray:
    return np.array([len(str(q).split()) for q in queries], dtype=np.float32)


def scalar_features(scores: np.ndarray, order: np.ndarray, kb_intents: np.ndarray, queries,
                    top_k: int) -> np.ndarray:
    rows = np.arange(len(scores))[:, None]
    top = scores[rows, order[:, :top_k]]                       # (n, k) best-first
    top_intents = kb_intents[order[:, :top_k]]
    agreement = (top_intents == top_intents[:, :1]).mean(axis=1)
    return np.column_stack([top[:, 0], top[:, 0] - top[:, 1], top.mean(axis=1), agreement,
                            query_length(queries)]).astype(np.float32)


def build_features(query_emb: np.ndarray, scores: np.ndarray, order: np.ndarray, kb_intents: np.ndarray,
                   queries, top_k: int) -> np.ndarray:
    """Classifier input: the 5 scalar features followed by the query embedding."""
    return np.hstack([scalar_features(scores, order, kb_intents, queries, top_k), query_emb])
