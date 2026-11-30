"""Escalation service: API + UI in one container.

  GET  /                 UI (static page that calls the API below)
  POST /v1/escalation    decision, probability, top KB matches, optional word-level explanation
  POST /v1/chat          full turn: escalate to a human, or answer (LLM if enabled, else top KB answer)
  GET  /v1/model         which model version is live
  POST /admin/reload     re-check the registry alias now (X-Admin-Token); the poller does it every 30s
  GET  /healthz /readyz  liveness (process up) / readiness (model loaded)
  GET  /metrics          Prometheus
Run: uvicorn src.serving.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from src.common.logs import configure_logging
from src.serving.llm import PROMPT_VERSION, write_answer
from src.serving.model_store import ModelStore
from src.serving.settings import Settings, get_settings
from src.serving.telemetry import ANSWERS, PredictionLog, record_decision

log = logging.getLogger("api")
STATIC = Path(__file__).parent / "static"
HANDOFF_MESSAGE = ("I'm connecting you with a member of our support team. Your ticket is {ticket}; "
                   "an agent will pick it up shortly.")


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
async def poll_registry(store: ModelStore, interval: int) -> None:
    """Follow the registry alias, so promotion and rollback reach the API without a restart."""
    while True:
        await asyncio.sleep(interval)
        try:
            if await asyncio.to_thread(store.refresh):
                log.info("registry alias moved, new model live", extra={"model_version": store.info["model_version"]})
        except Exception:
            log.exception("registry poll failed; keeping the current model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    store = ModelStore(settings.model_dir, settings.model_uri)
    await asyncio.to_thread(store.load)
    app.state.store = store
    app.state.predictions = PredictionLog(settings.prediction_log_path, settings.log_raw_queries)
    poller = asyncio.create_task(poll_registry(store, settings.reload_interval_s)) if settings.model_uri else None
    yield
    if poller:
        poller.cancel()


app = FastAPI(title="Escalation support service", version="1.0.0", lifespan=lifespan)
Instrumentator(should_group_status_codes=True, should_instrument_requests_inprogress=True,
               excluded_handlers=["/metrics", "/healthz", "/readyz"]).instrument(app).expose(
    app, include_in_schema=False)
SettingsDep = Annotated[Settings, Depends(get_settings)]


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


def live_model(request: Request):
    model, info = request.app.state.store.current()
    if model is None:
        raise HTTPException(503, "model not loaded yet")
    return model, info


def score(request: Request, query: str, explain: bool) -> tuple[dict, dict]:
    """Shared by /v1/escalation and /v1/chat: predict, record metrics + prediction log."""
    model, info = live_model(request)
    result = model.predict([query])[0]
    if explain:
        result["explanation"] = model.explain(query)
    record_decision(result["escalate"], result["probability"], result["top_matches"][0]["score"])
    request.app.state.predictions.write(request.state.request_id, query, result, info["model_version"])
    log.info("decision", extra={"request_id": request.state.request_id, "model_version": info["model_version"],
                                "decision": "escalate" if result["escalate"] else "answer"})
    return result, info


# ------------------------------------------------------------------ routes
@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.post("/v1/escalation", response_model=EscalationResponse)
def escalation(body: EscalationRequest, request: Request):
    result, info = score(request, body.query, body.explain)
    return EscalationResponse(**result, model_version=info["model_version"], request_id=request.state.request_id)


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request, settings: SettingsDep):
    result, info = await run_in_threadpool(score, request, body.query, False)
    common = {"probability": result["probability"], "model_version": info["model_version"],
              "prompt_version": PROMPT_VERSION, "request_id": request.state.request_id}
    if result["escalate"]:
        ticket = f"T-{uuid.uuid4().hex[:8].upper()}"     # TODO: create the ticket in a real helpdesk
        ANSWERS.labels("handoff").inc()
        return ChatResponse(answer=HANDOFF_MESSAGE.format(ticket=ticket), escalated=True, source="handoff",
                            ticket_id=ticket, **common)
    answer, source = await write_answer(settings, body.query, [m["text"] for m in result["top_matches"]])
    ANSWERS.labels(source).inc()
    return ChatResponse(answer=answer, escalated=False, source=source, **common)


@app.get("/v1/model")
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
