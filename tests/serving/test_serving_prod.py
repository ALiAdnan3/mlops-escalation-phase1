"""Production serving: serving.registry (REST client), serving.head (HeadManager, RegistryHead),
serving.drift.load_reference, and the wiring in serving.app (lazy encoder, client IP, batched /explain, Upstash)."""
import io
import json
import sys
import types
import urllib.error
import urllib.parse
import urllib.request

import fakeredis
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from serving import app as appmod, drift, head as headmod, reply
from serving.app import create_app
from serving.onnx_encoder import HashEncoder
from serving.registry import Registry, RegistryError, _NoAuthOnForeignRedirect
from src.model import RetrievalEscalationModel

INTENTS = ["complaint", "track_order", "payment_issue"]


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_model(seed=0, texts=True, threshold=0.5):
    rng = np.random.default_rng(seed)
    m = RetrievalEscalationModel(None, threshold, _unit(rng, 12), np.array(INTENTS * 4), {"hf_id": "x"}, "retr+emb", 3,
                                 kb_ids=[f"kb{i}" for i in range(12)] if texts else None,
                                 kb_texts=[f"answer {i}" for i in range(12)] if texts else None)
    qs, emb = [f"query number {i}" for i in range(60)], _unit(rng, 60)
    X = m.features(qs, emb)
    m.classifier = LogisticRegression(max_iter=500).fit(X, (X[:, 0] > np.median(X[:, 0])).astype(int))
    return m


# ---------------------------------------------------------------------------------------------- registry
class Resp:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b""))


class FakeServer:
    """Answers the MLflow REST paths the client uses; `routes` maps a path to bytes / dict / HTTP status int."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, req, timeout=None):
        url = urllib.parse.urlparse(req.full_url)
        self.calls.append((url.path, dict(urllib.parse.parse_qsl(url.query)), req.get_header("Authorization")))
        r = self.routes.get(url.path)
        if r is None or isinstance(r, int):
            raise http_error(r or 404)
        return Resp(r if isinstance(r, bytes) else json.dumps(r).encode())


RUN = {"run": {"info": {"artifact_uri": "mlflow-artifacts:/0/abc123/artifacts"}}}
LISTING = {
    "/api/2.0/mlflow/artifacts/list": None,  # filled per test (depends on query)
}


def registry(routes, **kw):
    srv = FakeServer(routes)
    return Registry("https://dagshub.example/u/r.mlflow/", "user", "tok", opener=srv, **kw), srv


def test_basic_auth_and_trailing_slash():
    reg, srv = registry({"/u/r.mlflow/api/2.0/mlflow/runs/get": RUN})
    assert reg.run("abc")["info"]["artifact_uri"].startswith("mlflow-artifacts:")
    assert srv.calls[0][2] == "Basic dXNlcjp0b2s="            # user:tok
    assert srv.calls[0][1] == {"run_id": "abc"}


def test_model_version_tags_and_alias_normalised():
    mv = {"model_version": {"version": "5", "run_id": "abc", "tags": [{"key": "data_version", "value": "d1"}]}}
    reg, _ = registry({"/u/r.mlflow/api/2.0/mlflow/model-versions/get": mv,
                       "/u/r.mlflow/api/2.0/mlflow/registered-models/alias": mv})
    assert reg.model_version("escalation-model", "5")["tags"] == {"data_version": "d1"}
    assert reg.alias("escalation-model", "champion")["run_id"] == "abc"


def test_find_artifact_walks_directories():
    def lister(req, timeout=None):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(req.full_url).query))
        tree = {"model": [{"path": "model/MLmodel", "is_dir": False}, {"path": "model/artifacts", "is_dir": True},
                          {"path": "model/code", "is_dir": True}],
                "model/artifacts": [{"path": "model/artifacts/escalation_model.joblib", "is_dir": False}],
                "model/code": [{"path": "model/code/src", "is_dir": True}], "model/code/src": []}
        return Resp(json.dumps({"files": tree[q["path"]]}).encode())

    reg = Registry("https://h/x.mlflow", opener=lister)
    assert reg.find_artifact("abc", "escalation_model.joblib") == "model/artifacts/escalation_model.joblib"
    with pytest.raises(RegistryError, match="not found"):
        reg.find_artifact("abc", "nope.joblib")


def test_download_via_proxy_builds_the_server_path(tmp_path):
    base = "/u/r.mlflow"
    reg, srv = registry({f"{base}/api/2.0/mlflow/runs/get": RUN,
                         f"{base}/api/2.0/mlflow-artifacts/artifacts/0/abc123/artifacts/model/artifacts/h.joblib": b"BYTES"})
    out = reg.download("abc123", "model/artifacts/h.joblib", tmp_path / "d" / "h.joblib")
    assert out.read_bytes() == b"BYTES" and reg.last_strategy == "mlflow-artifacts"
    assert not list((tmp_path / "d").glob("*.part"))


def test_download_falls_back_to_get_artifact(tmp_path):
    base = "/u/r.mlflow"
    reg, srv = registry({f"{base}/api/2.0/mlflow/runs/get": {"run": {"info": {"artifact_uri": "s3://bucket/x"}}},
                         f"{base}/get-artifact": b"CLASSIC"})
    assert reg.download("abc123", "model/h.joblib", tmp_path / "h").read_bytes() == b"CLASSIC"
    assert reg.last_strategy == "get-artifact"
    assert srv.calls[-1][1] == {"path": "model/h.joblib", "run_uuid": "abc123"}


def test_download_error_lists_every_attempt(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)     # third strategy fails at import: no real network
    reg, _ = registry({})
    with pytest.raises(RegistryError) as e:
        reg.download("abc", "model/h.joblib", tmp_path / "h")
    msg = str(e.value)
    assert "mlflow-artifacts:" in msg and "get-artifact:" in msg and "404" in msg
    assert not (tmp_path / "h").exists()


def test_network_error_is_a_registry_error():
    def boom(req, timeout=None):
        raise urllib.error.URLError("dns")
    with pytest.raises(RegistryError, match="failed"):
        Registry("https://h/x.mlflow", opener=boom).run("abc")


def test_authorization_not_forwarded_to_another_host():
    h = _NoAuthOnForeignRedirect()
    req = urllib.request.Request("https://dagshub.com/a", headers={"Authorization": "Basic x"})
    new = h.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "https://s3.example.com/obj")
    assert "Authorization" not in new.headers
    same = h.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, "https://dagshub.com/b")
    assert same.headers.get("Authorization") == "Basic x"


def test_from_env_uses_params_yaml_and_ignores_mlflow_tracking_uri(tmp_path, monkeypatch):
    p = tmp_path / "params.yaml"
    p.write_text("train:\n  tracking_uri: https://dagshub.com/u/r.mlflow\n", encoding="utf-8")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///other.db")
    monkeypatch.setenv("DAGSHUB_USERNAME", "u")
    monkeypatch.setenv("DAGSHUB_TOKEN", "t")
    reg = Registry.from_env(p)
    assert reg.base == "https://dagshub.com/u/r.mlflow" and reg._auth.startswith("Basic ")


# ---------------------------------------------------------------------------------------------- head manager
class FakeRegistry:
    """Registry stand-in: versions -> model objects; counts downloads."""

    def __init__(self, models, alias_version="1"):
        self.models, self.alias_version = models, alias_version
        self.downloads, self.alias_calls, self.last_strategy = [], 0, "fake"

    def alias(self, name, alias):
        self.alias_calls += 1
        return {"version": self.alias_version, "run_id": f"run{self.alias_version}", "tags": {}}

    def model_version(self, name, version):
        if version not in self.models:
            raise RegistryError(f"no version {version}")
        return {"version": version, "run_id": f"run{version}000", "tags": {"data_version": f"data{version}"}}

    def find_artifact(self, run_id, filename, root="model"):
        return f"model/artifacts/{filename}"

    def download(self, run_id, artifact_path, dest):
        self.downloads.append(run_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models[run_id[3:4]], dest)
        return dest


def champ(redis, version):
    redis.set("champion", json.dumps({"version": version, "run_id": f"run{version}000"}))


@pytest.fixture
def redis():
    return fakeredis.FakeRedis(decode_responses=True)


def test_registry_head_requires_kb_texts():
    with pytest.raises(headmod.HeadUnavailable, match="re-register"):
        headmod.RegistryHead(make_model(texts=False), "1", "d")


def test_registry_head_scores_and_tags_model(redis):
    h = headmod.RegistryHead(make_model(threshold=0.4), "7", "dv")
    rng = np.random.default_rng(1)
    emb = _unit(rng, 3)
    out = h.score_batch(["a b", "c", "d e f"], emb)
    assert len(out) == 3 and out[0]["model"] == {"version": "7", "data_version": "dv"}
    assert len(out[0]["matches"]) == 3 and out[0]["threshold"] == 0.4
    one = h.score(emb[1], "c")
    assert one == out[1]
    assert h.threshold == 0.4


def test_manager_follows_champion_and_downloads_once(redis, tmp_path):
    reg = FakeRegistry({"1": make_model(0), "2": make_model(1)})
    champ(redis, "1")
    mgr = headmod.HeadManager(redis, reg, tmp_path, refresh_s=0)
    h1 = mgr.current()
    assert h1.version == "1" and h1.data_version == "data1" and reg.downloads == ["run1000"]
    assert mgr.current() is h1 and reg.downloads == ["run1000"]            # same champion: no new download
    champ(redis, "2")
    h2 = mgr.current()
    assert h2.version == "2" and h2 is not h1 and reg.downloads == ["run1000", "run2000"]


def test_manager_checks_redis_at_most_every_refresh_s(redis, tmp_path):
    reg = FakeRegistry({"1": make_model(0), "2": make_model(1)})
    champ(redis, "1")
    mgr = headmod.HeadManager(redis, reg, tmp_path, refresh_s=3600)
    mgr.current()
    champ(redis, "2")
    assert mgr.current().version == "1"                                     # not due yet


def test_default_refresh_is_shorter_than_the_canary_wait(monkeypatch):
    monkeypatch.delenv("HEAD_REFRESH_S", raising=False)
    assert headmod.manager_from_env().refresh_s == headmod.REFRESH_S < 10


def test_manager_keeps_previous_head_when_refresh_fails(redis, tmp_path):
    reg = FakeRegistry({"1": make_model(0)})
    champ(redis, "1")
    mgr = headmod.HeadManager(redis, reg, tmp_path, refresh_s=0)
    h1 = mgr.current()
    champ(redis, "9")                                                       # not in the registry
    assert mgr.current() is h1 and "no version 9" in mgr.last_error


def test_manager_falls_back_to_registry_alias_without_champion_key(redis, tmp_path):
    reg = FakeRegistry({"1": make_model(0)}, alias_version="1")
    mgr = headmod.HeadManager(redis, reg, tmp_path)
    assert mgr.current().version == "1" and reg.alias_calls == 1


def test_manager_without_redis_uses_alias(tmp_path):
    reg = FakeRegistry({"1": make_model(0)})
    assert headmod.HeadManager(None, reg, tmp_path).current().version == "1"


def test_manager_without_anything_returns_none_and_throttles(tmp_path):
    reg = FakeRegistry({})
    mgr = headmod.HeadManager(None, reg, tmp_path, retry_s=3600)
    assert mgr.current() is None and mgr.current() is None
    assert reg.alias_calls == 1 and "not in the registry" not in (mgr.last_error or "")   # one attempt only
    assert mgr.last_error


def test_manager_reuses_cached_file(redis, tmp_path):
    champ(redis, "1")
    reg = FakeRegistry({"1": make_model(0)})
    headmod.HeadManager(redis, reg, tmp_path).current()
    reg2 = FakeRegistry({"1": make_model(0)})
    assert headmod.HeadManager(redis, reg2, tmp_path).current().version == "1" and reg2.downloads == []


def test_corrupt_cache_is_removed_and_reported(redis, tmp_path):
    champ(redis, "1")
    reg = FakeRegistry({"1": make_model(0)})
    mgr = headmod.HeadManager(redis, reg, tmp_path, retry_s=0)
    mgr.current()
    target = next(tmp_path.rglob("escalation_model.joblib"))
    target.write_bytes(b"not a pickle")
    mgr2 = headmod.HeadManager(redis, reg, tmp_path, retry_s=0)
    assert mgr2.current() is None and "cannot load head" in mgr2.last_error and not target.exists()
    assert mgr2.current().version == "1"                                    # next try re-downloads


def test_redis_down_falls_back_to_alias(tmp_path):
    class Down:
        def get(self, k):
            raise ConnectionError("down")
    reg = FakeRegistry({"1": make_model(0)})
    assert headmod.HeadManager(Down(), reg, tmp_path).current().version == "1"


def test_static_head_never_touches_redis_or_registry():
    h = headmod.StubHead()
    mgr = headmod.HeadManager(static=h)
    assert mgr.current() is h


def test_manager_from_env_head_path(tmp_path, monkeypatch):
    p = tmp_path / "head.joblib"
    joblib.dump(make_model(0), p)
    monkeypatch.setenv("HEAD_PATH", str(p))
    h = headmod.manager_from_env(None).current()
    assert h.version == "local" and len(h.model.kb_ids) == 12


def test_load_head_contract_signature_and_error(monkeypatch):
    monkeypatch.delenv("HEAD_PATH", raising=False)
    monkeypatch.setattr(headmod, "_registry_from_env", lambda: None)
    with pytest.raises(headmod.HeadUnavailable):
        headmod.load_head(None)


# ---------------------------------------------------------------------------------------------- drift reference
def test_load_reference_fallbacks(tmp_path):
    assert drift.load_reference(tmp_path / "missing.json") is drift.STUB_REFERENCE
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert drift.load_reference(bad) is drift.STUB_REFERENCE
    good = tmp_path / "ref.json"
    good.write_text(json.dumps({"version": 1, "n": 5, "escalation_rate": 0.3, "features": {"top1": {}}}), encoding="utf-8")
    assert drift.load_reference(good)["n"] == 5


# ---------------------------------------------------------------------------------------------- app wiring
class Enc8:
    """8-dim hash encoder matching the toy KB of make_model."""
    def encode(self, texts, is_query=True):
        return HashEncoder().encode(texts)[:, :8] / np.maximum(
            np.linalg.norm(HashEncoder().encode(texts)[:, :8], axis=1, keepdims=True), 1e-9)


def real_app(redis, tmp_path, **kw):
    redis.set("champion", json.dumps({"version": "1", "run_id": "run1000"}))
    mgr = headmod.HeadManager(redis, FakeRegistry({"1": make_model(0)}), tmp_path, refresh_s=0)
    return create_app(redis=redis, head=mgr, encoder=Enc8(), **kw), mgr


def test_predict_health_with_registry_head(redis, tmp_path):
    app, _ = real_app(redis, tmp_path)
    c = TestClient(app)
    r = c.post("/predict", json={"query": "where is my order"})
    assert r.status_code == 200
    b = r.json()
    assert b["model"] == {"version": "1", "data_version": "data1"} and len(b["matches"]) == 3
    assert b["matches"][0]["text"].startswith("answer ")
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model"]["version"] == "1" and h["head_loaded_at"]
    rows = [json.loads(x) for x in redis.lrange("window", 0, -1)]
    assert rows and rows[0]["top1"] == b["matches"][0]["score"]


def test_champion_switch_is_picked_up_without_restart(redis, tmp_path):
    redis.set("champion", json.dumps({"version": "1", "run_id": "run1000"}))
    reg = FakeRegistry({"1": make_model(0), "2": make_model(1)})
    mgr = headmod.HeadManager(redis, reg, tmp_path, refresh_s=0)
    c = TestClient(create_app(redis=redis, head=mgr, encoder=Enc8()))
    assert c.post("/predict", json={"query": "a b"}).json()["model"]["version"] == "1"
    redis.set("champion", json.dumps({"version": "2", "run_id": "run2000"}))
    assert c.post("/predict", json={"query": "a b"}).json()["model"]["version"] == "2"


def test_503_when_no_head_then_recovers(redis, tmp_path):
    reg = FakeRegistry({})
    mgr = headmod.HeadManager(redis, reg, tmp_path, retry_s=0)
    c = TestClient(create_app(redis=redis, head=mgr, encoder=Enc8()))
    r = c.post("/predict", json={"query": "hello there"})
    assert r.status_code == 503 and r.json() == {"detail": "model not ready"}
    assert c.get("/health").json()["status"] == "degraded"
    reg.models["1"] = make_model(0)
    reg.alias_version = "1"
    assert c.post("/predict", json={"query": "hello there"}).status_code == 200


def test_encoder_factory_is_retried_until_it_works(redis, tmp_path):
    calls = []

    def factory():
        calls.append(1)
        if len(calls) == 1:
            raise FileNotFoundError("assets missing")
        return Enc8()

    redis.set("champion", json.dumps({"version": "1", "run_id": "run1000"}))
    mgr = headmod.HeadManager(redis, FakeRegistry({"1": make_model(0)}), tmp_path)
    c = TestClient(create_app(redis=redis, head=mgr, encoder=factory))
    assert c.post("/predict", json={"query": "hello there"}).status_code == 503
    assert c.post("/predict", json={"query": "hello there"}).status_code == 200
    assert c.post("/predict", json={"query": "hello again"}).status_code == 200 and len(calls) == 2


def test_explain_scores_all_variants_in_one_batch(redis, tmp_path):
    app, mgr = real_app(redis, tmp_path)
    head = mgr.current()
    seen = []
    orig = head.score_batch
    head.score_batch = lambda qs, embs: (seen.append(len(qs)), orig(qs, embs))[1]
    q = " ".join(f"w{i}" for i in range(40))
    r = TestClient(app).post("/explain", json={"query": q})
    assert r.status_code == 200 and len(r.json()["tokens"]) == 32
    assert seen == [33]                                                      # base + 32 occlusions, one call


def test_client_ip_is_set_for_the_handler_and_reset_after(redis, tmp_path, monkeypatch):
    app, _ = real_app(redis, tmp_path)
    got = []
    monkeypatch.setattr(reply, "build_reply", lambda *a, **k: (got.append(reply.CLIENT_IP.get()),
                        {"reply": "x", "reply_path": "template", "fallback_reason": None})[1])
    c = TestClient(app)
    c.post("/reply", json={"query": "where is my order"}, headers={"x-forwarded-for": "203.0.113.9, 10.0.0.1"})
    c.post("/reply", json={"query": "where is my order"}, headers={"x-real-ip": "198.51.100.4"})
    c.post("/reply", json={"query": "where is my order"})
    assert got[0] == "203.0.113.9" and got[1] == "198.51.100.4" and got[2] == "testclient"
    assert reply.CLIENT_IP.get() is None


def test_make_redis_none_without_env(monkeypatch):
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    assert appmod.make_redis() is None


def test_make_redis_builds_upstash_client(monkeypatch):
    fake = types.ModuleType("upstash_redis")
    fake.Redis = lambda url, token: ("client", url, token)
    monkeypatch.setitem(sys.modules, "upstash_redis", fake)
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://x.upstash.io")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "tok")
    assert appmod.make_redis() == ("client", "https://x.upstash.io", "tok")


def test_default_app_imports_without_env_and_degrades(monkeypatch):
    for k in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "HEAD_PATH", "DAGSHUB_USERNAME", "DAGSHUB_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ENCODER_DIR", "/nonexistent")
    monkeypatch.setattr(headmod, "_registry_from_env", lambda: None)      # no network in tests
    c = TestClient(appmod.build_default_app())
    assert c.get("/health").json()["status"] == "degraded"
    assert c.post("/predict", json={"query": "hello there"}).status_code in (503,)
