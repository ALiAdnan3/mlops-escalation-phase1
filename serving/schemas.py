"""Pydantic models for the HTTP contract (docs/contracts.md section 2). Owner: C.

Changing a field here changes the contract: needs a PR both B and C approve.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, BaseModel, StringConstraints

MAX_QUERY_CHARS = 500


def _not_blank(v: str) -> str:
    if not v.strip():
        raise ValueError("query must not be blank")
    return v


Query = Annotated[
    str, StringConstraints(min_length=1, max_length=MAX_QUERY_CHARS), AfterValidator(_not_blank)
]

ReplyPath = Literal["template", "llm"]
FallbackReason = Literal[
    "llm_disabled", "timeout", "error", "empty", "placeholder_leak", "daily_cap", "rate_cap"
]


class ModelInfo(BaseModel):
    version: str
    data_version: str


class Match(BaseModel):
    kb_id: str
    intent: str
    text: str
    score: float


class Prediction(BaseModel):
    """The /predict object without request_id (also nested in /reply)."""

    query: str
    escalate: bool
    probability: float
    threshold: float
    intent: str
    intent_confidence: float
    matches: list[Match]
    model: ModelInfo
    latency_ms: float


class PredictRequest(BaseModel):
    query: Query


class PredictResponse(Prediction):
    request_id: str


class ReplyRequest(BaseModel):
    query: Query
    fields: Optional[dict[str, str]] = None


class ToolCall(BaseModel):
    name: str
    args: dict
    result: dict
    simulated: bool


class ReplyResponse(BaseModel):
    request_id: str
    prediction: Prediction
    reply: str
    reply_path: ReplyPath
    fallback_reason: Optional[FallbackReason]
    tool: Optional[ToolCall]
    ticket_id: Optional[str]
    latency_ms: float


class ExplainRequest(BaseModel):
    query: Query


class TokenDelta(BaseModel):
    text: str
    delta: float


class ExplainResponse(BaseModel):
    method: Literal["occlusion"]
    base_probability: float
    tokens: list[TokenDelta]
    latency_ms: float


class FeedbackRequest(BaseModel):
    request_id: str
    query: Query
    predicted_escalate: bool
    correct_escalate: bool
    comment: Optional[Annotated[str, StringConstraints(max_length=1000)]] = None


class FeedbackResponse(BaseModel):
    ok: bool


class LlmInfo(BaseModel):
    enabled: bool
    calls_today: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model: Optional[ModelInfo]
    head_loaded_at: Optional[str]
    redis: bool
    llm: LlmInfo
