"""Contract tests: pin the HTTP JSON shapes of docs/contracts.md section 2.

Key sets are written out literally (not derived from serving.schemas) so a schema change that
breaks the contract fails here. Run with `python -m pytest tests/serving`.
"""
import json

import fakeredis
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.head import StubHead
from serving.onnx_encoder import HashEncoder

PREDICT_KEYS = {"request_id", "query", "escalate", "probability", "threshold", "intent",
                "intent_confidence", "matches", "model", "latency_ms"}
PREDICTION_KEYS = PREDICT_KEYS - {"request_id"}
MATCH_KEYS = {"kb_id", "intent", "text", "score"}
REPLY_KEYS = {"request_id", "prediction", "reply", "reply_path", "fallback_reason", "tool", "ticket_id",
              "latency_ms"}
TOOL_KEYS = {"name", "args", "result", "simulated"}
EXPLAIN_KEYS = {"method", "base_probability", "tokens", "latency_ms"}
HEALTH_KEYS = {"status", "model", "head_loaded_at", "redis", "llm"}
DRIFT_KEYS = {"window_size", "features", "escalation_rate", "alert", "checked_at"}
DRIFT_ROW_KEYS = {"ts", "qlen_tokens", "qlen_chars", "top1", "gap12", "probability", "escalate"}
FALLBACKS = {None, "llm_disabled", "timeout", "error", "empty", "placeholder_leak", "daily_cap", "rate_cap"}


@pytest.fixture
def redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def client(redis):
    return TestClient(create_app(redis=redis, head=StubHead(), encoder=HashEncoder()))


def _find_query(client, route, want_escalate):
    for q in ["where is my order", "i want a refund now", "talk to a person", "this is a complaint",
              "cancel my order please", "payment failed", "hello", "track my refund", "delete account",
              "change my password", "invoice please", "new address", "shipping time", "bad service"]:
        r = client.post(route, json={"query": q}).json()
        pred = r.get("prediction", r)
        if pred["escalate"] == want_escalate:
            return q
    pytest.skip("stub head did not produce both outcomes on the probe queries")


def test_predict_shape(client):
    r = client.post("/predict", json={"query": "where is my order"})
    assert r.status_code == 200
    b = r.json()
    assert set(b) == PREDICT_KEYS
    assert isinstance(b["escalate"], bool)
    assert 0.0 <= b["probability"] <= 1.0
    assert len(b["matches"]) == 3 and all(set(m) == MATCH_KEYS for m in b["matches"])
    assert [m["score"] for m in b["matches"]] == sorted((m["score"] for m in b["matches"]), reverse=True)
    assert b["intent"] == b["matches"][0]["intent"] and b["intent_confidence"] == b["matches"][0]["score"]
    assert set(b["model"]) == {"version", "data_version"} and isinstance(b["model"]["version"], str)
    assert b["query"] == "where is my order"


@pytest.mark.parametrize("payload", [
    {}, {"query": ""}, {"query": "   "}, {"query": "x" * 501}, {"query": 123}, {"query": None},
    {"query": ["a"]}, {"q": "hi"}, [], "text",
])
@pytest.mark.parametrize("route", ["/predict", "/reply", "/explain"])
def test_bad_input_is_422(client, route, payload):
    r = client.post(route, json=payload)
    assert r.status_code == 422 and "detail" in r.json()


def test_invalid_json_is_422(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_query_length_limits(client):
    assert client.post("/predict", json={"query": "x"}).status_code == 200
    assert client.post("/predict", json={"query": "x" * 500}).status_code == 200


def test_unicode_and_odd_text_never_500(client):
    for q in ["héllo wörld", "😀😀 refund", "\n\t refund \n", "<script>alert(1)</script>", "a" * 500]:
        assert client.post("/predict", json={"query": q}).status_code == 200


def test_head_missing_is_503(redis):
    c = TestClient(create_app(redis=redis, head=None, encoder=HashEncoder()))
    for route in ("/predict", "/reply", "/explain"):
        r = c.post(route, json={"query": "hi"})
        assert r.status_code == 503 and r.json() == {"detail": "model not ready"}


def test_reply_shape_and_invariants(client):
    for want in (True, False):
        q = _find_query(client, "/reply", want)
        r = client.post("/reply", json={"query": q, "fields": {"order_number": "A123"}})
        assert r.status_code == 200
        b = r.json()
        assert set(b) == REPLY_KEYS and set(b["prediction"]) == PREDICTION_KEYS
        assert b["reply_path"] in {"template", "llm"} and b["fallback_reason"] in FALLBACKS
        assert isinstance(b["reply"], str) and b["reply"]
        if want:
            assert b["tool"] is None and b["ticket_id"]
        else:
            assert b["ticket_id"] is None
            assert b["tool"] is None or set(b["tool"]) == TOOL_KEYS


def test_reply_fields_optional_and_typed(client):
    assert client.post("/reply", json={"query": "where is my order"}).status_code == 200
    assert client.post("/reply", json={"query": "hi", "fields": "nope"}).status_code == 422


def test_explain_shape(client):
    r = client.post("/explain", json={"query": "i want a refund now"})
    assert r.status_code == 200
    b = r.json()
    assert set(b) == EXPLAIN_KEYS and b["method"] == "occlusion"
    assert [t["text"] for t in b["tokens"]] == ["i", "want", "a", "refund", "now"]
    assert all(set(t) == {"text", "delta"} for t in b["tokens"])


def test_explain_caps_at_32_tokens(client):
    b = client.post("/explain", json={"query": " ".join(["w"] * 100)}).json()
    assert len(b["tokens"]) == 32


def test_feedback_roundtrip(client, redis):
    body = {"request_id": "r1", "query": "hi", "predicted_escalate": False, "correct_escalate": True,
            "comment": None}
    assert client.post("/feedback", json=body).json() == {"ok": True}
    assert json.loads(redis.lrange("feedback", 0, -1)[0])["correct_escalate"] is True
    bad = {**body, "predicted_escalate": "maybe"}
    assert client.post("/feedback", json=bad).status_code == 422


def test_health_shape(client):
    b = client.get("/health").json()
    assert set(b) == HEALTH_KEYS and b["status"] == "ok" and b["redis"] is True
    assert set(b["model"]) == {"version", "data_version"}
    assert set(b["llm"]) == {"enabled", "calls_today"}


def test_health_degraded_without_redis_or_head():
    b = TestClient(create_app(redis=None, head=None, encoder=HashEncoder())).get("/health").json()
    assert b["status"] == "degraded" and b["model"] is None and b["redis"] is False


def test_metrics_requires_bearer(client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "secret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/metrics", headers={"Authorization": "Bearer secret"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")


def test_metrics_closed_when_token_unset(client, monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    assert client.get("/metrics", headers={"Authorization": "Bearer "}).status_code == 401


def test_drift_shape_and_small_window(client):
    for _ in range(3):
        client.post("/predict", json={"query": "where is my order"})
    b = client.get("/drift").json()
    assert set(b) == DRIFT_KEYS and b["window_size"] == 3 and b["alert"] is False
    assert set(b["escalation_rate"]) == {"reference", "current", "shift"}
    for f in b["features"].values():
        assert set(f) == {"psi", "ks_p", "drifted"}


def test_predict_writes_drift_row_and_counters(client, redis):
    client.post("/predict", json={"query": "where is my order"})
    client.post("/predict", json={"query": ""})  # 422: counted, no drift row
    rows = redis.lrange("window", 0, -1)
    assert len(rows) == 1 and set(json.loads(rows[0])) == DRIFT_ROW_KEYS
    m = redis.hgetall("metrics")
    assert m["req:/predict:200"] == "1" and m["req:/predict:422"] == "1"


def test_window_capped_at_200(client, redis):
    for i in range(205):
        client.post("/predict", json={"query": f"q{i}"})
    assert redis.llen("window") == 200


def test_unhandled_error_is_json_500(redis):
    class Boom(StubHead):
        def score(self, emb):
            raise RuntimeError("boom")
    c = TestClient(create_app(redis=redis, head=Boom(), encoder=HashEncoder()), raise_server_exceptions=False)
    r = c.post("/predict", json={"query": "hi"})
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}


def test_stub_server_importable_and_serves():
    from serving.stub_server import app
    c = TestClient(app)
    assert c.post("/predict", json={"query": "hi"}).status_code == 200
    r = c.options("/predict", headers={"Origin": "http://localhost:5173",
                                       "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
