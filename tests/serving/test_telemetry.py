"""serving/telemetry.py: Redis counters, command budget, Prometheus text. Owner: B."""
import json

import fakeredis
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from serving import telemetry
from serving.app import create_app
from serving.head import StubHead
from serving.onnx_encoder import HashEncoder

ROW = {"ts": 1, "qlen_tokens": 3, "qlen_chars": 17, "top1": 0.8, "gap12": 0.05, "probability": 0.9, "escalate": 1}


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


def families(text):
    """Parse with the official Prometheus parser: fails on any format error."""
    return {f.name: f for f in text_string_to_metric_families(text)}


def samples(text, name):
    return [(s.labels, s.value) for f in text_string_to_metric_families(text) for s in f.samples if s.name == name]


# ----------------------------------------------------------------------------- write path
def test_counts_request_latency_prediction_and_row(r):
    telemetry.record_request(r, "/predict", 200, 0.07, row=ROW, prediction={"escalate": True})
    m = r.hgetall("metrics")
    assert m["req:/predict:200"] == "1"
    assert m["lat:/predict:0.1"] == "1"             # 0.07 s falls in the le=0.1 bucket
    assert float(m["lat_sum:/predict"]) == pytest.approx(0.07)
    assert m["pred:escalate"] == "1"
    assert json.loads(r.lrange("window", 0, -1)[0]) == ROW


@pytest.mark.parametrize("lat,le", [(0.0, "0.05"), (0.05, "0.05"), (0.0501, "0.1"), (1.0, "1"),
                                    (4.99, "5"), (5.01, "+Inf"), (60, "+Inf"), (-1, "0.05")])
def test_bucket_boundaries(lat, le):
    assert telemetry.bucket_for(max(0.0, lat)) == le


def test_window_newest_first_and_capped(r):
    for i in range(205):
        telemetry.record_request(r, "/predict", 200, 0.01, row={**ROW, "ts": i})
    rows = r.lrange("window", 0, -1)
    assert len(rows) == 200 and json.loads(rows[0])["ts"] == 204


def test_5xx_counts_error_not_prediction(r):
    telemetry.record_request(r, "/reply", 500, 0.2, row=ROW, prediction={"escalate": False})
    m = r.hgetall("metrics")
    assert m["err:http_5xx"] == "1" and "pred:keep" not in m and r.llen("window") == 0


def test_redis_none_is_noop():
    telemetry.record_request(None, "/predict", 200, 0.1)  # must not raise


class CountingRedis:
    """Wraps fakeredis and counts every Redis command, including the ones queued in a pipeline."""

    def __init__(self):
        self.r = fakeredis.FakeRedis(decode_responses=True)
        self.n = 0

    def pipeline(self, transaction=True):
        outer, pipe = self, self.r.pipeline(transaction=transaction)

        class P:
            def __getattr__(self, name):
                attr = getattr(pipe, name)
                if name in ("execute",):
                    return attr
                def call(*a, **k):
                    outer.n += 1
                    return attr(*a, **k)
                return call
        return P()

    def __getattr__(self, name):
        attr = getattr(self.r, name)
        def call(*a, **k):
            self.n += 1
            return attr(*a, **k)
        return call


@pytest.mark.parametrize("status,row,pred", [(200, ROW, {"escalate": True}), (422, None, None),
                                             (500, ROW, {"escalate": False}), (200, None, None)])
def test_command_budget_at_most_6(status, row, pred):
    c = CountingRedis()
    telemetry.record_request(c, "/predict", status, 0.3, row=row, prediction=pred)
    assert c.n <= 6


def test_upstash_style_pipeline_with_exec():
    """upstash_redis pipelines have exec() instead of execute() and no transaction argument."""
    calls = []

    class Pipe:
        def __getattr__(self, name):
            if name == "execute":          # the real upstash pipeline has no execute()
                raise AttributeError(name)
            return lambda *a, **k: calls.append(name)

    class Upstash:
        def pipeline(self):
            return Pipe()

    telemetry.record_request(Upstash(), "/predict", 200, 0.1, row=ROW, prediction={"escalate": True})
    assert calls == ["hincrby", "hincrby", "hincrbyfloat", "hincrby", "lpush", "ltrim", "exec"]


# ----------------------------------------------------------------------------- read path
def test_render_is_valid_prometheus_with_contract_names(r):
    for lat in (0.01, 0.2, 0.2, 3.0):
        telemetry.record_request(r, "/predict", 200, lat, row=ROW, prediction={"escalate": lat > 1})
    telemetry.record_request(r, "/predict", 422, 0.001)
    telemetry.count(r, "tool:get_order_status")
    telemetry.count(r, "llm:ok")
    telemetry.count(r, "llm:fallback:timeout")
    text = telemetry.render_prometheus(r)
    fams = families(text)
    for name in ("app_requests", "app_request_latency_seconds", "app_predictions", "app_errors",
                 "app_tool_calls", "app_llm_replies", "app_metrics_redis_up"):
        assert name in fams, name
    assert ({"route": "/predict", "status": "200"}, 4.0) in samples(text, "app_requests_total")
    assert ({"label": "escalate"}, 1.0) in samples(text, "app_predictions_total")
    assert ({"label": "keep"}, 3.0) in samples(text, "app_predictions_total")
    assert ({"name": "get_order_status"}, 1.0) in samples(text, "app_tool_calls_total")
    llm = dict((s[0]["result"], s[1]) for s in samples(text, "app_llm_replies_total"))
    assert llm == {"ok": 1.0, "timeout": 1.0}


def test_histogram_is_cumulative_and_count_matches(r):
    for lat in (0.01, 0.07, 0.07, 0.3, 9.0):
        telemetry.record_request(r, "/reply", 200, lat)
    text = telemetry.render_prometheus(r)
    buckets = [(s[0]["le"], s[1]) for s in samples(text, "app_request_latency_seconds_bucket")]
    values = [v for _, v in buckets]
    assert values == sorted(values)                              # cumulative: never decreases
    assert dict(buckets) == {"0.05": 1, "0.1": 3, "0.25": 3, "0.5": 4, "1": 4, "2.5": 4, "5": 4, "+Inf": 5}
    assert samples(text, "app_request_latency_seconds_count") == [({"route": "/reply"}, 5.0)]
    assert samples(text, "app_request_latency_seconds_sum")[0][1] == pytest.approx(9.45)


def test_label_values_are_escaped(r):
    telemetry.count(r, 'err:bad "quote" \\ x')
    text = telemetry.render_prometheus(r)
    assert ({"type": 'bad "quote" \\ x'}, 1.0) in samples(text, "app_errors_total")


def test_model_version_from_champion_key(r):
    r.set("champion", json.dumps({"version": "4", "run_id": "x"}))
    assert ({"version": "4"}, 1.0) in samples(telemetry.render_prometheus(r), "app_model_version_info")


def test_bad_champion_key_is_ignored(r):
    r.set("champion", "not json")
    assert "app_model_version_info" not in telemetry.render_prometheus(r)


def test_render_without_or_with_broken_redis_never_raises():
    assert samples(telemetry.render_prometheus(None), "app_metrics_redis_up") == [({}, 0.0)]

    class Broken:
        def hgetall(self, key):
            raise ConnectionError("down")

    assert samples(telemetry.render_prometheus(Broken()), "app_metrics_redis_up") == [({}, 0.0)]


def test_empty_store_renders(r):
    families(telemetry.render_prometheus(r))   # parses, no samples needed


def test_drift_gauges_when_reference_available(r, monkeypatch):
    from serving import drift
    monkeypatch.setattr(drift, "load_reference", lambda: drift.STUB_REFERENCE, raising=False)
    telemetry.record_request(r, "/predict", 200, 0.1, row=ROW, prediction={"escalate": True})
    text = telemetry.render_prometheus(r)
    assert samples(text, "app_drift_alert") == [({}, 0.0)]
    assert {s[0]["feature"] for s in samples(text, "app_drift_psi")} == set(drift.FEATURES)


# ----------------------------------------------------------------------------- through the app
def test_metrics_endpoint_end_to_end(r, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "t")
    c = TestClient(create_app(redis=r, head=StubHead(), encoder=HashEncoder()))
    c.post("/predict", json={"query": "where is my order"})
    c.post("/predict", json={"query": ""})
    text = c.get("/metrics", headers={"Authorization": "Bearer t"}).text
    reqs = dict(((s[0]["route"], s[0]["status"]), s[1]) for s in samples(text, "app_requests_total"))
    assert reqs[("/predict", "200")] == 1 and reqs[("/predict", "422")] == 1


class UpstashLikePipeline:
    """Shape of upstash_redis.client.Pipeline: queued commands run on exec(); execute(command) is a different
    method that sends one raw command. Calling execute() with no argument is the bug this guards against."""

    def __init__(self, r):
        self.pipe = r.pipeline(transaction=False)

    def __getattr__(self, name):
        def queue(*a, **k):
            getattr(self.pipe, name)(*a, **k)
            return self
        return queue

    def execute(self, command):
        raise AssertionError("execute(command) is not how upstash_redis runs a pipeline")

    def exec(self):
        return self.pipe.execute()


class UpstashLikeRedis:
    def __init__(self, r):
        self.r = r

    def pipeline(self):          # no transaction= keyword, like upstash_redis
        return UpstashLikePipeline(self.r)


def test_record_request_with_an_upstash_style_pipeline(r):
    telemetry.record_request(UpstashLikeRedis(r), "/predict", 200, 0.12,
                             row={"qlen_tokens": 3}, prediction={"escalate": False})
    assert r.hget(telemetry.METRICS_KEY, "req:/predict:200") == "1"
    assert r.hget(telemetry.METRICS_KEY, "pred:keep") == "1"
    assert r.llen(telemetry.WINDOW_KEY) == 1
