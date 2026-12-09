"""Head = retrieval-feature model + threshold + KB, loaded from the registry. Owner: C.

    Head.score(emb, query)            one query  -> the /predict fields (no request_id, query, latency)
    Head.score_batch(queries, embs)   many       -> list of the same (used by /explain: one batch)
    HeadManager.current()             the head to serve; follows Redis `champion` (checked at most every
                                      `refresh_s` seconds), downloads the registry artifact to /tmp on change
    StubHead                          deterministic fake scores for tests and `serving.stub_server`

Contract change vs docs/contracts.md section 4: `score(emb, query)`, not `score(emb)`. The length features
come from the query text, so the embedding alone is not enough.

    python -m serving.head --probe    # real download of the champion, load, one scored query (needs creds)
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger("serving.head")

MODEL_NAME = "escalation-model"
HEAD_FILE = "escalation_model.joblib"
DEFAULT_CACHE = "/tmp/escalation-head"
REFRESH_S = 5.0   # keep below retrain.yml's 10 s wait: the canary expects the new version right after it
_INTENTS = ["complaint", "contact_human_agent", "payment_issue", "track_order", "cancel_order", "track_refund"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HeadUnavailable(RuntimeError):
    """No head can be served (no champion, download failed, artifact unusable)."""


class Head:
    version: str
    data_version: str
    threshold: float
    loaded_at: str

    @property
    def model_info(self) -> dict:
        return {"version": self.version, "data_version": self.data_version}

    def score_batch(self, queries: list[str], embs: np.ndarray) -> list[dict]:
        raise NotImplementedError

    def score(self, emb: np.ndarray, query: str) -> dict:
        return self.score_batch([query], np.asarray(emb, dtype=np.float32)[None, :])[0]


class RegistryHead(Head):
    """A RetrievalEscalationModel (src.model) with its registry identity."""

    def __init__(self, model, version: str, data_version: str, run_id: str | None = None):
        if getattr(model, "kb_ids", None) is None or getattr(model, "kb_texts", None) is None:
            raise HeadUnavailable("this head carries no KB ids/texts; re-register it (`dvc repro register`)")
        if not hasattr(model, "score_batch"):
            raise HeadUnavailable(f"{type(model).__name__} has no score_batch; not a retrieval head")
        self.model, self.version, self.data_version, self.run_id = model, str(version), str(data_version), run_id
        self.threshold = float(model.threshold)
        self.loaded_at = _now()

    def score_batch(self, queries: list[str], embs: np.ndarray) -> list[dict]:
        outs = self.model.score_batch(list(queries), np.asarray(embs, dtype=np.float32))
        info = self.model_info
        return [{**o, "model": info} for o in outs]

    @classmethod
    def from_file(cls, path: str | Path, version: str = "local", data_version: str = "local", run_id=None):
        import joblib
        return cls(joblib.load(path), version, data_version, run_id)


class StubHead(Head):
    """Deterministic function of the embedding (tests, stub server)."""

    def __init__(self, version: str = "0", data_version: str = "stub", threshold: float = 0.37):
        self.version, self.data_version, self.threshold = version, data_version, threshold
        self.loaded_at = _now()

    def score_batch(self, queries: list[str], embs: np.ndarray) -> list[dict]:
        out = []
        for emb in np.atleast_2d(np.asarray(embs, dtype=np.float32)):
            u = (zlib.crc32(emb.tobytes()) % 1000) / 1000.0
            k = int(u * 1000) % len(_INTENTS)
            matches = [{"kb_id": f"kb{k + j}", "intent": _INTENTS[(k + j) % len(_INTENTS)],
                        "text": f"STUB knowledge-base answer {j + 1}.",
                        "score": round(0.85 - 0.05 * j - 0.01 * u, 4)} for j in range(3)]
            out.append({"escalate": bool(u >= self.threshold), "probability": round(u, 4),
                        "threshold": self.threshold, "intent": matches[0]["intent"],
                        "intent_confidence": matches[0]["score"], "matches": matches, "model": self.model_info})
        return out


# --------------------------------------------------------------------------------------- champion lookup
def _text(x) -> str | None:
    if x is None:
        return None
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def read_champion(redis) -> dict | None:
    """Redis `champion` -> {version, run_id, ...} or None when absent/unreadable."""
    if redis is None:
        return None
    try:
        raw = _text(redis.get("champion"))
        rec = json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001 - Redis down or malformed: fall back to the registry alias
        log.exception("could not read the champion key")
        return None
    return rec if isinstance(rec, dict) and rec.get("version") else None


def fetch_head(registry, version: str, run_id: str | None, cache_dir: str | Path = DEFAULT_CACHE,
               name: str = MODEL_NAME) -> RegistryHead:
    """Download (or reuse from the cache dir) the head of one registry version and load it."""
    mv = registry.model_version(name, version)
    run_id = mv.get("run_id") or run_id
    if not run_id:
        raise HeadUnavailable(f"{name} v{version} has no run id")
    target = Path(cache_dir) / f"v{version}-{run_id[:8]}" / HEAD_FILE
    if not target.is_file():
        remote = registry.find_artifact(run_id, HEAD_FILE, "model")
        registry.download(run_id, remote, target)
        log.info("head v%s downloaded via %s (%d bytes)", version, registry.last_strategy, target.stat().st_size)
    try:
        return _load(target, version, mv["tags"].get("data_version", "unknown"), run_id)
    except HeadUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt cache or incompatible pickle
        target.unlink(missing_ok=True)
        raise HeadUnavailable(f"cannot load head v{version}: {exc!r}") from exc


def _load(path: Path, version: str, data_version: str, run_id: str | None) -> RegistryHead:
    import joblib
    return RegistryHead(joblib.load(path), version, data_version, run_id)


class HeadManager:
    """Serves one head and swaps it when the champion changes. Thread-safe; never raises from `current()`.

    static: a fixed head (HEAD_PATH, tests); no registry or Redis lookups happen.
    On a failed refresh the previous head keeps serving; with no head yet `current()` returns None (503).
    """

    def __init__(self, redis=None, registry=None, cache_dir: str | Path = DEFAULT_CACHE, refresh_s: float = REFRESH_S,
                 static: Head | None = None, name: str = MODEL_NAME, retry_s: float = 10.0):
        self.redis, self.registry, self.cache_dir, self.name = redis, registry, cache_dir, name
        self.refresh_s, self.retry_s = refresh_s, retry_s
        self._head: Head | None = static
        self._static = static is not None
        self._checked = 0.0
        self._lock = threading.Lock()
        self.last_error: str | None = None

    def current(self) -> Head | None:
        if self._static:
            return self._head
        if self._head is not None:
            if time.monotonic() - self._checked < self.refresh_s:
                return self._head
            if not self._lock.acquire(blocking=False):
                return self._head                   # another thread is refreshing; keep serving
        else:
            if self._checked and time.monotonic() - self._checked < self.retry_s:
                return None                         # failed a moment ago; do not hammer Redis/registry
            self._lock.acquire()                    # first load: concurrent callers wait for it
            if self._head is not None or (self._checked and time.monotonic() - self._checked < self.retry_s):
                self._lock.release()
                return self._head
        try:
            self._refresh()
        finally:
            self._lock.release()
        return self._head

    def _refresh(self) -> None:
        self._checked = time.monotonic()
        try:
            rec = read_champion(self.redis)
            if rec is None:
                if self.registry is None:
                    raise HeadUnavailable("no champion in Redis and no registry configured")
                mv = self.registry.alias(self.name, "champion")
                rec = {"version": str(mv["version"]), "run_id": mv.get("run_id")}
            version = str(rec["version"])
            if self._head is not None and self._head.version == version:
                return
            if self.registry is None:
                raise HeadUnavailable("registry not configured")
            self._head = fetch_head(self.registry, version, rec.get("run_id"), self.cache_dir, self.name)
            self.last_error = None
            log.info("serving head v%s (data %s)", self._head.version, self._head.data_version)
        except Exception as exc:  # noqa: BLE001 - keep serving the previous head
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.error("head refresh failed: %s", self.last_error)


def load_head(redis, mlflow_client=None) -> Head:
    """One-shot: read Redis `champion` (or the registry alias) and load that head. Raises HeadUnavailable.
    Registry and cache dir come from the environment (see manager_from_env); `mlflow_client` is accepted
    for contract compatibility and unused."""
    mgr = manager_from_env(redis)
    head = mgr.current()
    if head is None:
        raise HeadUnavailable(mgr.last_error or "no head")
    return head


def _registry_from_env():
    from serving.registry import Registry
    try:
        return Registry.from_env()
    except Exception:  # noqa: BLE001
        log.exception("registry not configured")
        return None


def manager_from_env(redis=None) -> HeadManager:
    """HEAD_PATH set -> that file is served as is (offline / docker smoke). Otherwise registry + Redis."""
    path = os.environ.get("HEAD_PATH")
    if path:
        return HeadManager(static=RegistryHead.from_file(path, os.environ.get("HEAD_VERSION") or "local"))
    return HeadManager(redis, _registry_from_env(), os.environ.get("HEAD_CACHE_DIR") or DEFAULT_CACHE,
                       refresh_s=float(os.environ.get("HEAD_REFRESH_S") or REFRESH_S))


def _probe() -> int:
    """Real download of the champion, load, and one scored query. Prints what worked."""
    reg = _registry_from_env()
    if reg is None:
        print("probe: no registry (params.yaml train.tracking_uri; DAGSHUB_USERNAME/DAGSHUB_TOKEN)")
        return 2
    mv = reg.alias(MODEL_NAME, "champion")
    run_id = mv["run_id"]
    print(f"champion alias -> v{mv['version']} run {run_id} tags {mv['tags']}")
    print("run artifact_uri:", reg.run(run_id)["info"].get("artifact_uri"))
    head = fetch_head(reg, str(mv["version"]), run_id, cache_dir="/tmp/escalation-probe")
    print(f"download strategy: {reg.last_strategy or 'cached'}")
    m = head.model
    print(f"loaded {type(m).__name__}: kb={len(m.kb_intents)} threshold={head.threshold:.4f}")
    try:
        from serving.onnx_encoder import OnnxEncoder
        enc = OnnxEncoder.from_dir(Path(__file__).parent / "assets")
        out = head.score(enc.encode(["I want to talk to a human agent"])[0], "I want to talk to a human agent")
        print("score:", {k: out[k] for k in ("escalate", "probability", "intent", "intent_confidence")})
    except Exception as exc:  # noqa: BLE001
        print(f"scoring skipped ({exc!r})")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_probe() if "--probe" in sys.argv else 0)
