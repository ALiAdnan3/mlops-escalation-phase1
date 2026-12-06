"""FastAPI app implementing docs/contracts.md section 2. Owner: C.

Scaffold state: `create_app` takes its collaborators as arguments; the module-level `app` is wired to
the STUB head and encoder. P2 replaces the wiring (registry head, ONNX encoder, Upstash) and keeps
the routes and shapes.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from serving import drift, reply, telemetry, tools
from serving.head import Head, StubHead
from serving.onnx_encoder import HashEncoder
from serving.schemas import (
    ExplainRequest, ExplainResponse, FeedbackRequest, FeedbackResponse, HealthResponse,
    PredictRequest, PredictResponse, ReplyRequest, ReplyResponse,
)

log = logging.getLogger("serving")
ROUTES = {"/predict", "/reply", "/explain", "/feedback", "/health", "/metrics", "/drift"}
MAX_OCCLUSION_TOKENS = 32  # one encoder batch of at most 32 variants


def create_app(redis=None, head: Head | None = None, encoder=None,
               reference: dict | None = None, cors_origins: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Escalation service", version="phase2-scaffold")
    app.state.redis = redis
    app.state.head = head
    app.state.encoder = encoder
    app.state.reference = reference or drift.STUB_REFERENCE

    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])

    # ---- helpers ----------------------------------------------------------------------------
    def get_head() -> Head:
        h = app.state.head
        if h is None:
            raise HTTPException(status_code=503, detail="model not ready")
        return h

    def predict(query: str, request: Request) -> dict:
        t0 = time.perf_counter()
        head = get_head()
        emb = app.state.encoder.encode([query])[0]
        out = head.score(emb)
        pred = {"query": query, **out, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        top = out["matches"]
        request.state.prediction = pred
        request.state.row = {
            "ts": int(time.time()),
            "qlen_tokens": len(query.split()),
            "qlen_chars": len(query),
            "top1": top[0]["score"],
            "gap12": round(top[0]["score"] - top[1]["score"], 4),
            "probability": out["probability"],
            "escalate": int(out["escalate"]),
        }
        return pred

    # ---- middleware: one telemetry call per request, never breaks the response -------------------
    @app.middleware("http")
    async def telemetry_mw(request: Request, call_next):
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:  # unexpected bug: JSON 500, never a crash
            log.exception("unhandled error")
            response = JSONResponse({"detail": "internal error"}, status_code=500)
            status = 500
        route = request.url.path if request.url.path in ROUTES else "other"
        try:
            telemetry.record_request(app.state.redis, route, status, time.perf_counter() - t0,
                                     row=getattr(request.state, "row", None),
                                     prediction=getattr(request.state, "prediction", None))
        except Exception:
            log.exception("telemetry failed")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    # ---- routes ---------------------------------------------------------------------------------
    @app.post("/predict", response_model=PredictResponse)
    def post_predict(body: PredictRequest, request: Request):
        pred = predict(body.query, request)
        return {"request_id": str(uuid.uuid4()), **pred}

    @app.post("/reply", response_model=ReplyResponse)
    def post_reply(body: ReplyRequest, request: Request):
        t0 = time.perf_counter()
        pred = predict(body.query, request)
        fields = body.fields or {}
        tool = tools.run_tool(pred["intent"], pred["escalate"], fields)
        ticket = tools.create_ticket(app.state.redis, pred) if pred["escalate"] else None
        built = reply.build_reply(pred, fields, tool, app.state.redis)
        return {
            "request_id": str(uuid.uuid4()), "prediction": pred, "reply": built["reply"],
            "reply_path": built["reply_path"], "fallback_reason": built["fallback_reason"],
            "tool": tool, "ticket_id": ticket,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @app.post("/explain", response_model=ExplainResponse)
    def post_explain(body: ExplainRequest):
        """Occlusion on whitespace tokens: drop one token, re-score, report probability change.
        Only the first 32 tokens are scored (one encoder batch)."""
        t0 = time.perf_counter()
        head = get_head()
        words = body.query.split()[:MAX_OCCLUSION_TOKENS]
        variants = [body.query] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        embs = app.state.encoder.encode(variants)
        probs = [head.score(e)["probability"] for e in embs]
        base = probs[0]
        return {
            "method": "occlusion", "base_probability": base,
            "tokens": [{"text": w, "delta": round(p - base, 4)} for w, p in zip(words, probs[1:])],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @app.post("/feedback", response_model=FeedbackResponse)
    def post_feedback(body: FeedbackRequest):
        r = app.state.redis
        if r is None:
            raise HTTPException(status_code=503, detail="storage unavailable")
        row = {**body.model_dump(), "ts": int(time.time())}
        try:
            r.lpush("feedback", json.dumps(row))
        except Exception:
            log.exception("feedback store failed")
            raise HTTPException(status_code=503, detail="storage unavailable")
        return {"ok": True}

    @app.get("/health", response_model=HealthResponse)
    def get_health():
        r = app.state.redis
        redis_ok, calls = False, 0
        if r is not None:
            try:
                r.ping()
                redis_ok = True
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                calls = int(r.get(f"llm_calls:{today}") or 0)
            except Exception:
                redis_ok = False
        h = app.state.head
        return {
            "status": "ok" if (h is not None and redis_ok) else "degraded",
            "model": {"version": h.version, "data_version": h.data_version} if h else None,
            "head_loaded_at": h.loaded_at if h else None,
            "redis": redis_ok,
            "llm": {"enabled": os.environ.get("LLM_PROVIDER", "") == "openai", "calls_today": calls},
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def get_metrics(request: Request):
        token = os.environ.get("METRICS_TOKEN", "")
        got = request.headers.get("authorization", "")
        # unset token = endpoint closed
        if not token or not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
            raise HTTPException(status_code=401, detail="unauthorized")
        return PlainTextResponse(telemetry.render_prometheus(app.state.redis),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/drift")
    def get_drift():
        r = app.state.redis
        rows = [json.loads(x) for x in r.lrange("window", 0, 199)] if r is not None else []
        return drift.compute_drift(app.state.reference, rows)

    return app


# Scaffold wiring (STUBS). P2 replaces this with the registry head, ONNX encoder and Upstash client.
app = create_app(redis=None, head=StubHead(), encoder=HashEncoder())
