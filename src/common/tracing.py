"""Distributed tracing with OpenTelemetry (the vendor-neutral standard for traces, metrics and logs).

A *trace* is one request's journey; each step is a *span* with a start, a duration and attributes.
FastAPI requests and outgoing httpx calls (LLM, registry reload, Airflow) get spans automatically;
`span()` adds our own steps (model.predict, model.explain...). Spans go over OTLP/HTTP to Grafana Alloy,
which forwards them to Tempo; Grafana shows the waterfall and links it to the log lines (trace_id).

Off unless OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. http://alloy:4318), so tests and laptops need nothing.
The trace context travels in the W3C `traceparent` header, so the trainer's call to /admin/reload
shows up in the same trace as the retrain that caused it.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from opentelemetry import trace

log = logging.getLogger("tracing")
_tracer = trace.get_tracer("escalation")


def setup_tracing(service_name: str, app=None) -> bool:
    """Install the OTLP exporter and auto-instrumentation. Returns False (and does nothing) when unset."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))   # endpoint from the env var
    trace.set_tracer_provider(provider)
    HTTPXClientInstrumentor().instrument()
    if app is not None:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics")
    log.info("tracing on: %s -> %s", service_name, os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"])
    return True


@contextmanager
def span(name: str, **attributes):
    """A child span around a block; a no-op span when tracing is off."""
    with _tracer.start_as_current_span(name) as s:
        for k, v in attributes.items():
            s.set_attribute(k, v)
        yield s
