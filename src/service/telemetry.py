"""Metrics, JSON logs and the prediction log. Names follow the interface contract in
ARCHITECTURE_AND_DECISIONS.md (Grafana dashboards and alert rules depend on them)."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

ESCALATIONS = Counter("support_escalation_decisions_total", "Escalation decisions", ["decision"])
PROBABILITY = Histogram("support_escalation_probability", "Predicted escalation probability",
                        buckets=[i / 10 for i in range(1, 11)])
TOP1 = Histogram("support_retrieval_top1_score", "Cosine similarity of the best KB answer",
                 buckets=[i / 20 for i in range(1, 21)])
ANSWERS = Counter("support_answers_total", "Chat answers by source", ["source"])
LLM_REQUESTS = Counter("support_llm_requests_total", "LLM calls by outcome", ["outcome"])
LLM_LATENCY = Histogram("support_llm_latency_seconds", "LLM call latency",
                        buckets=[0.25, 0.5, 1, 2, 4, 8, 16, 32])
TOOL_CALLS = Counter("support_tool_calls_total", "Agent tool calls", ["tool", "outcome"])
MODEL_INFO = Gauge("support_model_info", "Model currently served (value is always 1)",
                   ["model_version", "data_version", "git_sha"])


def set_model_info(info: dict) -> None:
    MODEL_INFO.clear()                       # exactly one live series, even after a hot swap
    MODEL_INFO.labels(str(info.get("model_version")), str(info.get("data_version")),
                      str(info.get("git_sha"))[:12]).set(1)


def record_decision(escalate: bool, probability: float, top1: float) -> None:
    ESCALATIONS.labels("escalate" if escalate else "answer").inc()
    PROBABILITY.observe(probability)
    TOP1.observe(top1)


class JsonFormatter(logging.Formatter):
    FIELDS = ("request_id", "route", "status", "latency_ms", "decision", "model_version")

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)), "level": record.levelname,
               "logger": record.name, "msg": record.getMessage()}
        out.update({k: getattr(record, k) for k in self.FIELDS if hasattr(record, k)})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    logging.getLogger("uvicorn.access").disabled = True    # our middleware writes one line per request


class PredictionLog:
    """Append-only JSONL of model inputs/outputs; the drift job reads it. Stores a hash of the query and
    the derived features, not the raw text, unless log_raw is on."""

    def __init__(self, path: str, log_raw: bool):
        self.path, self.log_raw = Path(path), log_raw
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, request_id: str, query: str, result: dict, model_version: str) -> None:
        record = {"ts": time.time(), "request_id": request_id,
                  "query_sha": hashlib.sha256(query.encode()).hexdigest()[:16],
                  "probability": result["probability"], "escalate": result["escalate"],
                  "top_intent": result["top_matches"][0]["intent"], "model_version": model_version,
                  **result["features"]}
        if self.log_raw:
            record["query"] = query
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
