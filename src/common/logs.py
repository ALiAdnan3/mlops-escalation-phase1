"""Structured JSON logs, one object per line: Loki/Grafana can filter on any field.

Every line carries the current OpenTelemetry trace id when tracing is on, so Grafana can jump from a
log line to its trace (Tempo) and back. Fields come from `extra={...}` on the logging call.
"""
from __future__ import annotations

import json
import logging
import time

from opentelemetry import trace


class JsonFormatter(logging.Formatter):
    FIELDS = ("request_id", "route", "status", "latency_ms", "decision", "model_version", "client")

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)), "level": record.levelname,
               "logger": record.name, "msg": record.getMessage()}
        out.update({k: getattr(record, k) for k in self.FIELDS if hasattr(record, k)})
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:                                  # only when tracing is configured
            out["trace_id"] = format(ctx.trace_id, "032x")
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
