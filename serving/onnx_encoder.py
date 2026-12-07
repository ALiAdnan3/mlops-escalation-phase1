"""Query encoder. Owner: C.

STUB: `HashEncoder` is a deterministic bag-of-hashed-tokens encoder with the same interface as the
real ONNX encoder (P2). It exists so the API, UI and tests run without model files.
"""
from __future__ import annotations

import zlib

import numpy as np

DIM = 384


class HashEncoder:
    """STUB. encode(texts) -> float32 array (n, 384), rows L2-normalised."""

    dim = DIM

    def encode(self, texts: list[str], is_query: bool = True) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                out[i, zlib.crc32(tok.encode("utf-8")) % DIM] += 1.0
            if not out[i].any():
                out[i, 0] = 1.0  # empty text -> fixed unit vector, never a zero vector
            out[i] /= np.linalg.norm(out[i])
        return out


class OnnxEncoder:
    """Real encoder (onnxruntime + tokenizers, CLS pooling, L2). Implemented in P2."""

    dim = DIM

    def __init__(self, model_path: str, tokenizer_path: str):
        raise NotImplementedError("OnnxEncoder is implemented in P2")

    def encode(self, texts: list[str], is_query: bool = True) -> np.ndarray:
        raise NotImplementedError
