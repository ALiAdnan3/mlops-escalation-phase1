"""Escalation service: API + UI in one container.

  GET  /                 UI (static page that calls the API below)
  POST /v1/escalation    decision, probability, top KB matches, optional word-level explanation
  POST /v1/chat          full turn: escalate to a human, or answer (LLM if enabled, else top KB answer)
  GET  /v1/model         which model version is live
  POST /admin/reload     re-check the registry alias now (X-Admin-Token); the poller does it every 30s
  GET  /healthz /readyz  liveness (process up) / readiness (model loaded)
/v1/* routes are rate limited per client, optionally need an API key, and shed load when saturated
(protection.py). SHADOW_MODEL_URI scores requests with a second model off the response path (shadow.py).
  GET  /metrics          Prometheus
Run: uvicorn src.serving.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from slowapi.errors import RateLimitExceeded

from src.agent import graph as agent_graph
from src.common.logs import configure_logging
from src.common.tracing import setup_tracing, span
from src.serving.llm import PROMPT_VERSION
from src.serving.model_store import ModelStore
from src.serving.protection import RATE_LIMIT, LoadShedder, limiter, protect, rate_limited, require_api_key
from src.serving.settings import Settings, get_settings
from src.serving.shadow import Shadow
from src.serving.telemetry import ANSWERS, PredictionLog, record_decision

log = logging.getLogger("api")
STATIC = Path(__file__).parent / "static"


# ------------------------------------------------------------------ schemas
class EscalationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500, examples=["I want to talk to a real person about my bill"])
    explain: bool = True


class Match(BaseModel):
    kb_id: int
    intent: str
    score: float
    text: str


class WordContribution(BaseModel):
    word: str
    contribution: float


class EscalationResponse(BaseModel):
    escalate: bool
    probability: float
    threshold: float
    top_matches: list[Match]
    features: dict[str, float]
    explanation: list[WordContribution] | None = None
    model_version: str
    request_id: str


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    escalated: bool
    source: str                       # "llm" | "extractive" | "handoff"
    ticket_id: str | None = None
    tool_calls: list[dict] = []
    probability: float
    model_version: str
    prompt_version: str
    request_id: str


# ------------------------------------------------------------------ app
async def poll_registry(store: ModelStore, shadow: Shadow | None, interval: int) -> None:
    """Follow the registry aliases, so promotion and rollback reach the API without a restart."""
    while True:
        await asyncio.sleep(interval)
        try:
            if store.model_uri and await asyncio.to_thread(store.refresh):
                log.info("registry alias moved, new model live", extra={"model_version": store.info["model_version"]})
        except Exception:
            log.exception("registry poll failed; keeping the current model")
        if shadow:
            await asyncio.to_thread(shadow.refresh)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    store = ModelStore(settings.model_dir, settings.model_uri)
    await asyncio.to_thread(store.load)
    app.state.store = store
    app.state.predictions = PredictionLog(settings.prediction_log_path, settings.log_raw_queries)
    app.state.agent = agent_graph.build()
    app.state.shadow = Shadow(settings.shadow_model_uri) if settings.shadow_model_uri else None
    if app.state.shadow:
        await asyncio.to_thread(app.state.shadow.refresh)
    poller = None
    if settings.model_uri or app.state.shadow:
        poller = asyncio.create_task(poll_registry(store, app.state.shadow, settings.reload_interval_s))
    yield
    if poller:
        poller.cancel()


app = FastAPI(title="Escalation support service", version="1.0.0", lifespan=lifespan)
Instrumentator(should_group_status_codes=True, should_instrument_requests_inprogress=True,
               excluded_handlers=["/metrics", "/healthz", "/readyz"]).instrument(app).expose(
    app, include_in_schema=False)
SettingsDep = Annotated[Settings, Depends(get_settings)]
_settings = get_settings()

# rate limiting (slowapi): limiter on app.state, 429 handler with Retry-After
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limited)
setup_tracing("escalation-api", app)          # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
_shedder = LoadShedder(_settings.max_inflight)


# registered before request_context, so request_context wraps it and logs shed/oversized requests too
@app.middleware("http")
async def protection(request: Request, call_next):
    return await protect(request, call_next, _shedder, _settings.max_body_bytes)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request id in/out + one JSON log line per request (Loki indexes these)."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error", extra={"request_id": request_id, "route": request.url.path})
        response = JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
    response.headers["x-request-id"] = request_id
    if request.url.path not in ("/metrics", "/healthz", "/readyz"):
        log.info("request", extra={"request_id": request_id, "route": request.url.path,
                                   "status": response.status_code,
                                   "latency_ms": round((time.perf_counter() - start) * 1000, 1)})
    return response


# added last = outermost, so even early refusals from `protection` (411/413/503) carry CORS headers
if _settings.cors_origin_list:      # browsers may call the API only from these origins
    app.add_middleware(CORSMiddleware, allow_origins=_settings.cors_origin_list, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"])


def live_model(request: Request):
    model, info = request.app.state.store.current()
    if model is None:
        raise HTTPException(503, "model not loaded yet")
    return model, info


def score(request: Request, query: str, explain: bool, keep_model: bool = False) -> tuple[dict, dict]:
    """Shared by /v1/escalation and /v1/chat: predict, record metrics + prediction log.
    keep_model=True adds the model object under "_model" (for the agent's search_kb tool)."""
    model, info = live_model(request)
    with span("model.predict", model_version=info["model_version"]):
        result = model.predict([query])[0]
    if explain:
        with span("model.explain"):
            result["explanation"] = model.explain(query)
    record_decision(result["escalate"], result["probability"], result["top_matches"][0]["score"])
    request.app.state.predictions.write(request.state.request_id, query, result, info["model_version"])
    log.info("decision", extra={"request_id": request.state.request_id, "model_version": info["model_version"],
                                "decision": "escalate" if result["escalate"] else "answer"})
    if keep_model:
        result["_model"] = model
    return result, info


# ------------------------------------------------------------------ routes
@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


def shadow_compare(request: Request, background: BackgroundTasks, query: str, result: dict) -> None:
    # runs after the response is sent; skipped when busy, so optional work never competes with live traffic
    # sampled: shadowing every request doubles model CPU (load test: p95 10 s vs 0.6 s without it)
    if request.app.state.shadow and not _shedder.busy and random.random() < get_settings().shadow_sample_rate:
        background.add_task(request.app.state.shadow.compare, query, result)


V1 = [Depends(require_api_key)]


@app.post("/v1/escalation", response_model=EscalationResponse, dependencies=V1)
@limiter.limit(RATE_LIMIT)
def escalation(body: EscalationRequest, request: Request, response: Response, background: BackgroundTasks):
    result, info = score(request, body.query, body.explain)
    shadow_compare(request, background, body.query, result)
    return EscalationResponse(**result, model_version=info["model_version"], request_id=request.state.request_id)


@app.post("/v1/chat", response_model=ChatResponse, dependencies=V1)
@limiter.limit(RATE_LIMIT)
async def chat(body: ChatRequest, request: Request, response: Response, background: BackgroundTasks,
               settings: SettingsDep):
    result, info = await run_in_threadpool(score, request, body.query, False, True)
    shadow_compare(request, background, body.query, result)
    common = {"probability": result["probability"], "model_version": info["model_version"],
              "prompt_version": PROMPT_VERSION, "request_id": request.state.request_id}
    # the agent: handoff (ticket) when the model escalates, otherwise LLM + tools, extractive fallback
    model = result.pop("_model")                       # the model that scored this request (no hot-swap race)
    try:
        with span("agent.run"):
            out = await agent_graph.answer(request.app.state.agent, model, settings, body.query, result)
    except Exception:                                   # an agent bug must not cost the customer an answer
        log.exception("agent failed; extractive fallback", extra={"request_id": request.state.request_id})
        top = result["top_matches"]
        out = {"answer": top[0]["text"] if top else "", "source": "extractive", "tool_calls": []}
    ANSWERS.labels(out["source"]).inc()
    return ChatResponse(answer=out["answer"], escalated=result["escalate"], source=out["source"],
                        ticket_id=out.get("ticket_id"), tool_calls=out.get("tool_calls") or [], **common)


@app.get("/v1/model", dependencies=V1)
def model_info(request: Request):
    model, info = live_model(request)
    return {**info, "threshold": model.threshold, "top_k": model.top_k,
            "embedding": model.embedder.spec.name, "kb_size": len(model.kb)}


@app.post("/admin/reload")
async def reload_model(request: Request, settings: SettingsDep,
                       x_admin_token: Annotated[str | None, Header()] = None):
    if not settings.admin_token or not hmac.compare_digest(x_admin_token or "", settings.admin_token):
        raise HTTPException(403, "admin endpoint disabled or bad token")
    changed = await asyncio.to_thread(request.app.state.store.refresh)
    return {"reloaded": changed, **request.app.state.store.info}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz(request: Request):
    store = getattr(request.app.state, "store", None)
    if store is None or not store.ready:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model_version": store.info.get("model_version")}
