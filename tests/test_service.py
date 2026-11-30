"""API contract tests. A tiny fake-embedder model replaces the real one, so no download is needed."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.serving import llm
from src.serving import main as service
from src.serving.model_store import ModelStore, parse_alias_uri
from src.serving.settings import get_settings
from src.training.features import build_features, rank_kb, similarity
from src.training.model import EscalationModel
from tests.test_features import fake_embedder


def make_model() -> EscalationModel:
    emb = fake_embedder()
    kb = pd.DataFrame({"kb_id": [0, 1, 2], "intent": ["get_refund", "contact_human_agent", "track_order"],
                       "text": ["you can get a refund", "an agent will help", "track your order here"]})
    kb_emb = emb.encode(kb["text"].tolist(), is_query=False)
    queries = ["i want a refund", "talk to a human agent", "where is my order", "human agent please"] * 3
    y = np.array([0, 1, 0, 1] * 3)
    q = emb.encode(queries, is_query=True)
    s = similarity(q, kb_emb)
    clf = LogisticRegression().fit(build_features(q, s, rank_kb(s), kb["intent"].to_numpy(), queries, 2), y)
    return EscalationModel(emb, kb, kb_emb, clf, 0.5, 2, meta={"model_version": "test-v1", "data_version": "dv",
                                                                 "git_sha": "abc"})


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    monkeypatch.setenv("LLM_ENABLED", "false")
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    get_settings.cache_clear()
    service.limiter.reset()                  # rate-limit counters are per process; start each test clean
    llm.breaker.record_success()             # and with a closed LLM circuit
    monkeypatch.setattr(ModelStore, "load", lambda self: self._swap(make_model(), {"source": "test"}))
    with TestClient(service.app) as c:
        yield c
    get_settings.cache_clear()


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["model_version"] == "test-v1"


def test_escalation_contract(client):
    r = client.post("/v1/escalation", json={"query": "please let me talk to a human agent"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"escalate", "probability", "threshold", "top_matches", "features", "explanation",
                         "model_version", "request_id"}
    assert body["escalate"] == (body["probability"] >= body["threshold"])
    assert [w["word"] for w in body["explanation"]] == "please let me talk to a human agent".split()
    assert r.headers["x-request-id"] == body["request_id"]


def test_explain_can_be_skipped(client):
    assert client.post("/v1/escalation", json={"query": "refund", "explain": False}).json()["explanation"] is None


@pytest.mark.parametrize("query", ["", "x" * 501])
def test_input_validation(client, query):
    assert client.post("/v1/escalation", json={"query": query}).status_code == 422


def test_chat_hands_off_when_escalating(client):
    body = client.post("/v1/chat", json={"query": "human agent please"}).json()
    assert body["escalated"] and body["source"] == "handoff" and body["ticket_id"].startswith("T-")


def test_chat_answers_from_kb_when_llm_disabled(client):
    body = client.post("/v1/chat", json={"query": "i want a refund"}).json()
    assert not body["escalated"] and body["source"] == "extractive" and body["answer"]


def test_chat_falls_back_when_llm_is_down(client, monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")     # nothing listens on port 9
    monkeypatch.setenv("LLM_TIMEOUT_S", "2")
    get_settings.cache_clear()
    body = client.post("/v1/chat", json={"query": "i want a refund"}).json()
    assert body["source"] == "extractive"
    metrics = client.get("/metrics").text       # refused on Linux, dropped (timeout) by some Windows firewalls
    assert 'outcome="error"' in metrics or 'outcome="timeout"' in metrics


def test_metrics_exposed(client):
    client.post("/v1/escalation", json={"query": "where is my order", "explain": False})
    text = client.get("/metrics").text
    for name in ("support_escalation_decisions_total", "support_escalation_probability_bucket",
                 "support_model_info", "http_request_duration_seconds_bucket"):
        assert name in text


def test_prediction_log_has_no_raw_query(client, tmp_path):
    client.post("/v1/escalation", json={"query": "secret account 12345", "explain": False})
    record = json.loads((tmp_path / "predictions.jsonl").read_text().splitlines()[-1])
    assert "query" not in record and "secret" not in json.dumps(record)
    assert {"probability", "escalate", "top1", "query_len", "model_version"} <= set(record)


def test_admin_reload_disabled_without_token(client):
    assert client.post("/admin/reload").status_code == 403


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Support escalation" in r.text


def test_parse_alias_uri():
    assert parse_alias_uri("models:/escalation-model@champion") == ("escalation-model", "champion")
    with pytest.raises(ValueError):
        parse_alias_uri("models:/escalation-model/3")


# ---------------------------------------------------------------- protection (rate limit, keys, shedding)
def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT", "3/minute")
    get_settings.cache_clear()
    codes = [client.post("/v1/escalation", json={"query": "refund please", "explain": False}) for _ in range(4)]
    assert [r.status_code for r in codes] == [200, 200, 200, 429]
    assert codes[0].headers["x-ratelimit-limit"] == "3" and "retry-after" in codes[3].headers


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "k1,k2")
    get_settings.cache_clear()
    body = {"query": "refund please", "explain": False}
    assert client.post("/v1/escalation", json=body).status_code == 401
    assert client.post("/v1/escalation", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.post("/v1/escalation", json=body, headers={"X-API-Key": "k2"}).status_code == 200


def test_security_headers_and_ui_csp(client):
    r = client.get("/")
    assert r.headers["x-content-type-options"] == "nosniff" and "frame-ancestors 'none'" in r.headers[
        "content-security-policy"]
    assert "content-security-policy" not in client.get("/healthz").headers     # /docs needs its CDN assets


def test_oversized_body_is_refused(client):
    r = client.post("/v1/escalation", content=b"x" * 20_000, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_overload_is_shed_with_503(client, monkeypatch):
    monkeypatch.setattr(service._shedder, "max_inflight", 0)       # as if every slot were busy
    r = client.post("/v1/escalation", json={"query": "refund please"})
    assert r.status_code == 503 and r.headers["retry-after"] == "1"


def test_shadow_model_compared_but_never_served(client, monkeypatch):
    from src.serving import shadow as shadow_mod
    monkeypatch.setenv("SHADOW_SAMPLE_RATE", "1")
    get_settings.cache_clear()
    s = shadow_mod.Shadow("models:/escalation-model@challenger")
    s.store._swap(make_model(), {"source": "test", "registry_version": "9"})
    monkeypatch.setattr(client.app.state, "shadow", s)
    before = shadow_mod.SHADOW_PREDICTIONS.labels("agree")._value.get()
    r = client.post("/v1/escalation", json={"query": "talk to a human agent", "explain": False})
    assert r.json()["model_version"] == "test-v1"                          # champion answered
    assert shadow_mod.SHADOW_PREDICTIONS.labels("agree")._value.get() == before + 1


def test_made_up_api_keys_do_not_get_their_own_rate_limit(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT", "2/minute")
    get_settings.cache_clear()
    codes = [client.post("/v1/escalation", json={"query": "refund please", "explain": False},
                         headers={"X-API-Key": f"random-{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]                  # all counted against the client IP


def test_body_without_content_length_is_refused(client):
    def chunks():
        yield b'{"query": "refund please"}'
    r = client.post("/v1/escalation", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 411 and r.headers["x-content-type-options"] == "nosniff"
