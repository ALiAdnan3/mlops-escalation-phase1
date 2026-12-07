"""Head = classifier + threshold + KB, loaded from the registry. Owner: C.

STUB: `StubHead` returns deterministic fake scores in the final field shapes.
`load_head` is replaced in P2 (reads Redis `champion`, downloads the artifact to /tmp).
"""
from __future__ import annotations

from datetime import datetime, timezone

import zlib

import numpy as np

_INTENTS = ["complaint", "contact_human_agent", "payment_issue", "track_order", "cancel_order", "track_refund"]


class Head:
    version: str
    data_version: str
    threshold: float
    loaded_at: str

    def score(self, emb: np.ndarray) -> dict:
        """emb: (384,) L2-normalised query embedding -> /predict fields without request_id, query, latency_ms:
        escalate, probability, threshold, intent, intent_confidence, matches[3], model."""
        raise NotImplementedError


class StubHead(Head):
    """STUB: deterministic function of the embedding."""

    def __init__(self, version: str = "0", data_version: str = "stub", threshold: float = 0.37):
        self.version = version
        self.data_version = data_version
        self.threshold = threshold
        self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def score(self, emb: np.ndarray) -> dict:
        u = (zlib.crc32(np.asarray(emb, dtype=np.float32).tobytes()) % 1000) / 1000.0  # deterministic in [0, 1)
        k = int(u * 1000) % len(_INTENTS)
        matches = [
            {
                "kb_id": f"kb{k + j}",
                "intent": _INTENTS[(k + j) % len(_INTENTS)],
                "text": f"STUB knowledge-base answer {j + 1}.",
                "score": round(0.85 - 0.05 * j - 0.01 * u, 4),
            }
            for j in range(3)
        ]
        return {
            "escalate": bool(u >= self.threshold),
            "probability": round(u, 4),
            "threshold": self.threshold,
            "intent": matches[0]["intent"],
            "intent_confidence": matches[0]["score"],
            "matches": matches,
            "model": {"version": self.version, "data_version": self.data_version},
        }


def load_head(redis, mlflow_client=None) -> Head:
    """STUB. Real: read Redis `champion`; if its version differs from the cached one, download the
    registry artifact to /tmp and rebuild the head."""
    return StubHead()
