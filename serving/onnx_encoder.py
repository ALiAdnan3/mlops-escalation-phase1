"""Query encoder for serving. Owner: C.

`OnnxEncoder`: onnxruntime + tokenizers, no torch. Same recipe as the training path
(sentence-transformers BAAI/bge-small-en-v1.5): `{{placeholders}}` -> words, optional query prefix,
truncate to max_seq_length, BERT forward, CLS pooling, L2 normalisation (done here in numpy).
scripts/check_parity.py pins it to the cached training embeddings.

`HashEncoder`: deterministic fake encoder with the same interface, for the stub server and tests.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np

DIM = 384
_PLACEHOLDER = re.compile(r"\{\{([^}]*)\}\}")
ENCODER_FILE, TOKENIZER_FILE, META_FILE = "encoder.onnx", "tokenizer.json", "encoder_meta.json"


def clean(text: str) -> str:
    """'{{Order Number}}' -> 'Order Number' (same rule as src.features.clean)."""
    return _PLACEHOLDER.sub(r"\1", str(text)).strip()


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
    """encode(texts, is_query=True) -> float32 (n, dim), L2-normalised, same as the training embeddings."""

    def __init__(self, model_path: str | Path, tokenizer_path: str | Path, max_seq_length: int = 128,
                 query_prefix: str = "", batch_size: int = 32, intra_op_threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.query_prefix, self.max_seq_length, self.batch_size = query_prefix, int(max_seq_length), int(batch_size)
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.tok.enable_truncation(max_length=self.max_seq_length)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")      # pad to the longest in the batch
        so = ort.SessionOptions()
        if intra_op_threads:
            so.intra_op_num_threads = int(intra_op_threads)
        self.sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.sess.get_inputs()}
        self.dim = int(self.sess.get_outputs()[0].shape[-1])

    @classmethod
    def from_dir(cls, asset_dir: str | Path, **kw) -> "OnnxEncoder":
        d = Path(asset_dir)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        return cls(d / ENCODER_FILE, d / TOKENIZER_FILE, max_seq_length=meta["max_seq_length"],
                   query_prefix=meta.get("query_prefix", ""), **kw)

    def _run(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.sess.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
        cls = hidden[:, 0, :].astype(np.float32)                   # CLS pooling
        return cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)

    def encode(self, texts: list[str], is_query: bool = True) -> np.ndarray:
        prefix = self.query_prefix if is_query else ""
        texts = [prefix + clean(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._run(texts[i:i + self.batch_size]) for i in range(0, len(texts), self.batch_size)])
