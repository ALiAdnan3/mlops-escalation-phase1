"""Drills (B): canary, traffic replay, rollback, retrain.yml."""
from __future__ import annotations

import json
import random
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts import canary, simulate_traffic
from src import rollback
from src.labels import add_labels, load_label_config

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- canary set
def test_canary_set_is_fixed_and_correctly_labelled():
    rows = canary.load_queries()
    assert len(rows) == 100 and sum(r["label_escalate"] for r in rows) == 30
    assert len({r["row_id"] for r in rows}) == 100
    df = add_labels(pd.DataFrame(rows).drop(columns="label_escalate"), load_label_config())
    assert df["label_escalate"].tolist() == [r["label_escalate"] for r in rows]
    assert all(0 < len(r["query"]) <= 500 for r in rows)


@pytest.mark.skipif(not (ROOT / "data/processed/test.parquet").exists(), reason="needs dvc pull")
def test_canary_queries_come_from_the_test_split_only():
    ids = {r["row_id"] for r in canary.load_queries()}
    proc = ROOT / "data" / "processed"
    assert ids <= set(pd.read_parquet(proc / "test.parquet").row_id)
    for split in ("train", "val"):
        assert not ids & set(pd.read_parquet(proc / f"{split}.parquet").row_id)


# ---------------------------------------------------------------- canary evaluation
def _results(pairs):
    return [{"label": lab, "status": 200 if esc is not None else 503, "escalate": esc, "latency_s": 0.1}
            for lab, esc in pairs]


def test_evaluate_passes_a_good_model():
    rep = canary.evaluate(_results([(1, 1)] * 30 + [(0, 0)] * 68 + [(0, 1)] * 2), "5", "5", 0.02, 0.85, 0.8)
    assert rep["passed"] and rep["checks"]["agreement"]["value"] == 0.98


@pytest.mark.parametrize("pairs, failing", [
    ([(1, 0)] * 30 + [(0, 0)] * 70, {"recall_escalate", "agreement"}),  # never escalates: 70% agreement
    ([(1, 1)] * 30 + [(0, 0)] * 67 + [(0, None)] * 3, {"error_rate"}),  # 3% errors
])
def test_evaluate_fails_out_of_bounds(pairs, failing):
    rep = canary.evaluate(_results(pairs), "5", None, 0.02, 0.85, 0.8)
    assert not rep["passed"]
    assert {k for k, c in rep["checks"].items() if not c["ok"]} == failing


def test_evaluate_checks_the_version():
    rep = canary.evaluate(_results([(1, 1), (0, 0)]), "4", "5", 0.02, 0.85, 0.8)
    assert not rep["passed"] and not rep["checks"]["model_version"]["ok"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app):
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server


def _oracle_app(version: str, flip_escalations: bool = False):
    """A service that answers with the true label (or never escalates)."""
    from fastapi import FastAPI

    labels = {r["query"]: r["label_escalate"] for r in canary.load_queries()}
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "model": {"version": version, "data_version": "x"}}

    @app.post("/predict")
    def predict(body: dict):
        esc = bool(labels.get(body["query"], 0)) and not flip_escalations
        return {"escalate": esc, "probability": 0.9 if esc else 0.1}

    return app


def test_canary_cli_against_live_services(tmp_path, capsys):
    base, server = _serve(_oracle_app("7"))
    try:
        out = tmp_path / "c.json"
        assert canary.main(["--url", base, "--expect-version", "7", "--out", str(out)]) == 0
        assert json.loads(out.read_text())["passed"]
        assert canary.main(["--url", base, "--expect-version", "8"]) == 1   # promotion did not take effect
    finally:
        server.should_exit = True
    base, server = _serve(_oracle_app("7", flip_escalations=True))
    try:
        assert canary.main(["--url", base, "--n", "100"]) == 1               # a bad model is caught
    finally:
        server.should_exit = True
    assert canary.main(["--url", f"http://127.0.0.1:{_free_port()}", "--n", "5"]) == 1  # unreachable
    assert "FAIL" in capsys.readouterr().out


def test_canary_retries_start_up_errors_once(monkeypatch):
    """A first 503 / connection error is retried once; a persistent one still counts as an error."""
    monkeypatch.setattr(canary.time, "sleep", lambda s: None)
    rows = [{"query": f"q{i}", "label_escalate": i % 2} for i in range(6)]
    calls: dict[str, int] = {}

    def flaky(base, query):                      # every query fails once, q5 always fails
        calls[query] = calls.get(query, 0) + 1
        if query == "q5" or calls[query] == 1:
            return (0 if query == "q1" else 503), "start-up"
        return 200, {"escalate": bool(int(query[1:]) % 2)}

    monkeypatch.setattr(canary, "predict", flaky)
    res = canary.score("http://x", rows, workers=2, retries=1)
    assert [r["attempts"] for r in res] == [2] * 6
    assert [r["status"] for r in res] == [200] * 5 + [503]
    assert res[5]["escalate"] is None and all(r["escalate"] == r["label"] for r in res[:5])
    rep = canary.evaluate(res, "5", "5", 0.2, 0.85, 0.8)
    assert rep["checks"]["error_rate"]["value"] == round(1 / 6, 4)

    calls.clear()
    res = canary.score("http://x", rows, workers=2, retries=0)          # retries off: errors stay errors
    assert sum(r["escalate"] is None for r in res) == 6


def test_canary_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr(canary.time, "sleep", lambda s: None)
    n = {"calls": 0}

    def bad_request(base, query):
        n["calls"] += 1
        return 422, {"detail": "bad"}

    monkeypatch.setattr(canary, "predict", bad_request)
    res = canary.score("http://x", [{"query": "q", "label_escalate": 1}], retries=3)
    assert n["calls"] == 1 and res[0]["attempts"] == 1 and res[0]["escalate"] is None
    assert canary.transient(0) and canary.transient(429) and canary.transient(502) and not canary.transient(404)


def test_canary_warmup_is_not_scored(monkeypatch):
    seen = []
    monkeypatch.setattr(canary, "predict", lambda base, q: (seen.append(q), (200, {"escalate": False}))[1])
    assert canary.warmup("http://x", 3) == 3 and len(seen) == 3
    assert canary.warmup("http://x", 0) == 0 and len(seen) == 3


# ---------------------------------------------------------------- traffic replay
def test_transforms_are_deterministic_and_bounded():
    q = "I want to cancel my order please, thank you"
    for sc in simulate_traffic.SCENARIOS:
        a = simulate_traffic.transform(q, sc, random.Random(1))
        assert a == simulate_traffic.transform(q, sc, random.Random(1)) and 0 < len(a) <= 500
    r = random.Random(0)
    assert simulate_traffic.transform(q, "clean", r) == q
    assert simulate_traffic.shout(q, r).startswith("I WANT TO CANCEL")
    assert len(simulate_traffic.verbose(q, r)) > 3 * len(q)
    s = simulate_traffic.slang(q, r)
    assert "pls" in s and "ty" in s and "ordr" in s
    assert simulate_traffic.typos("cancellation payment delivered tomorrow", random.Random(3), p=1.0) != \
        "cancellation payment delivered tomorrow"
    assert len(simulate_traffic.transform("x " * 400, "verbose", r)) == 500


def test_run_paces_and_summarises():
    sent, slept = [], []
    clock = [0.0]

    def sender(base, route, q):
        sent.append((route, q))
        return (200, {"escalate": len(sent) % 4 == 0}, 0.05) if len(sent) % 10 else (503, None, 0.05)

    def sleep(s):
        slept.append(s)
        clock[0] += s

    rep = simulate_traffic.run("http://x", ["a query", "another one"], "shout", 40, 10.0, sender=sender,
                               sleep=sleep, clock=lambda: clock[0], progress=0)
    assert len(sent) == 40 and all(r == "predict" and q.isupper() is not None for r, q in sent)
    assert rep["statuses"] == {"200": 36, "503": 4} and rep["error_rate"] == 0.1
    assert abs(sum(slept) - 3.9) < 1e-6   # 40 requests at 10/s: last one starts at 3.9 s
    assert 0 < rep["escalation_rate"] < 1


def test_reply_route_reads_the_nested_prediction():
    rep = simulate_traffic.run("http://x", ["q"], "clean", 3, 100.0, route="reply",
                               sender=lambda *a: (200, {"prediction": {"escalate": True}}, 0.01),
                               sleep=lambda s: None, progress=0)
    assert rep["escalation_rate"] == 1.0


def test_load_queries_from_json_and_parquet(tmp_path):
    texts, src = simulate_traffic.load_queries(ROOT / "scripts" / "assets" / "canary_queries.json")
    assert len(texts) == 100 and src.name == "canary_queries.json"
    p = tmp_path / "q.parquet"
    pd.DataFrame({"instruction": ["a", " ", "b"]}).to_parquet(p)
    assert simulate_traffic.load_queries(p)[0] == ["a", "b"]
    with pytest.raises(FileNotFoundError):
        simulate_traffic.load_queries(tmp_path / "missing.parquet")


def test_traffic_cli_against_a_live_service(tmp_path):
    base, server = _serve(_oracle_app("1"))
    try:
        out = tmp_path / "t.json"
        code = simulate_traffic.main(["--url", base, "--scenario", "mixed", "--n", "20", "--rate", "50",
                                      "--source", str(ROOT / "scripts/assets/canary_queries.json"),
                                      "--out", str(out)])
    finally:
        server.should_exit = True
    rep = json.loads(out.read_text())
    assert code == 0 and rep["statuses"] == {"200": 20} and rep["scenario"] == "mixed"


# ---------------------------------------------------------------- rollback
class FakeRegistry:
    def __init__(self, versions, alias=None, alias_supported=True):
        self.v = {str(x["version"]): SimpleNamespace(version=str(x["version"]), current_stage=x["stage"],
                                                     tags=dict(x.get("tags", {})), run_id=f"run{x['version']}",
                                                     last_updated_timestamp=x.get("ts", 0)) for x in versions}
        self.alias, self.alias_supported, self.calls = alias, alias_supported, []

    def get_model_version_by_alias(self, name, alias):
        if not self.alias_supported or self.alias is None:
            raise RuntimeError("alias not found")
        return self.v[self.alias]

    def search_model_versions(self, flt):
        return list(self.v.values())

    def transition_model_version_stage(self, name, version, stage, archive_existing_versions=False):
        self.calls.append(("stage", str(version), stage))
        self.v[str(version)].current_stage = stage

    def set_registered_model_alias(self, name, alias, version):
        if not self.alias_supported:
            raise RuntimeError("aliases not supported")
        self.calls.append(("alias", alias, str(version)))
        self.alias = str(version)

    def set_model_version_tag(self, name, version, key, value):
        self.calls.append(("tag", str(version), key))
        self.v[str(version)].tags[key] = value


class FakeRedis(dict):
    def set(self, k, v):
        self[k] = v

    def get(self, k):
        return dict.get(self, k)


VERSIONS = [
    {"version": 1, "stage": "Archived", "ts": 100},
    {"version": 2, "stage": "Archived", "ts": 300},                                  # previous champion
    {"version": 3, "stage": "Archived", "ts": 400, "tags": {"rejected": "1"}},        # rejected challenger
    {"version": 4, "stage": "Production", "ts": 500},                                # current champion
]


def test_rollback_restores_the_previous_champion():
    reg, r = FakeRegistry(VERSIONS, alias="4"), FakeRedis()
    rep = rollback.rollback(reg, r, "escalation-model", reason="canary failed")
    assert rep["status"] == "rolled_back" and (rep["from_version"], rep["to_version"]) == ("4", "2")
    assert reg.v["2"].current_stage == "Production" and reg.v["4"].current_stage == "Archived"
    assert reg.alias == "2" and "rolled_back" in reg.v["4"].tags and reg.v["4"].tags["rollback_reason"]
    champ = json.loads(r["champion"])
    assert set(champ) == {"version", "run_id", "artifact_uri", "updated_at"}
    assert champ["version"] == "2" and champ["artifact_uri"] == "models:/escalation-model/2"
    # a second rollback skips v4 (tagged rolled_back) and v3 (rejected)
    rep2 = rollback.rollback(reg, r, "escalation-model")
    assert rep2["to_version"] == "1"


def test_rollback_to_a_given_version_and_dry_run():
    reg, r = FakeRegistry(VERSIONS, alias="4"), FakeRedis()
    rep = rollback.rollback(reg, r, "escalation-model", to_version="1", dry_run=True)
    assert rep["status"] == "dry_run" and rep["to_version"] == "1"
    assert reg.calls == [] and "champion" not in r
    rep = rollback.rollback(reg, r, "escalation-model", to_version="9")
    assert rep["status"] == "nothing_to_roll_back" and "not found" in rep["detail"]


def test_nothing_to_roll_back():
    reg = FakeRegistry([{"version": 1, "stage": "Production"}], alias="1")
    rep = rollback.rollback(reg, FakeRedis(), "escalation-model")
    assert rep["status"] == "nothing_to_roll_back" and reg.calls == []


def test_without_alias_support_uses_the_production_stage():
    reg, r = FakeRegistry(VERSIONS, alias_supported=False), FakeRedis()
    rep = rollback.rollback(reg, r, "escalation-model")
    assert rep["from_version"] == "4" and rep["to_version"] == "2" and rep["alias_set"] is False
    assert reg.v["2"].current_stage == "Production" and json.loads(r["champion"])["version"] == "2"


def test_drill_force_then_rollback_returns_to_the_real_champion():
    reg, r = FakeRegistry(VERSIONS, alias="4"), FakeRedis()
    forced = rollback.rollback(reg, r, "escalation-model", to_version="1", tag_previous=False)
    assert forced["to_version"] == "1" and "rolled_back" not in reg.v["4"].tags
    reg.v["4"].last_updated_timestamp = 900                 # archiving updates the timestamp in MLflow
    back = rollback.rollback(reg, r, "escalation-model", reason="canary failed")
    assert (back["from_version"], back["to_version"]) == ("1", "4")
    assert json.loads(r["champion"])["version"] == "4" and "rolled_back" in reg.v["1"].tags


def test_cli_reports_errors_with_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(rollback, "_clients", lambda: (_ for _ in ()).throw(RuntimeError("no registry")))
    assert rollback.main(["--out", "unused.json"]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_cli_writes_the_report(monkeypatch, tmp_path):
    reg, r = FakeRegistry(VERSIONS, alias="4"), FakeRedis()
    monkeypatch.setattr(rollback, "_clients", lambda: (reg, r, "escalation-model"))
    out = tmp_path / "rb.json"
    assert rollback.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text())["to_version"] == "2"


def test_upstash_rest_client(monkeypatch):
    seen = []

    class Resp:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps(self.body).encode()

    def fake_urlopen(req, timeout):
        cmd = json.loads(req.data)
        seen.append((req.full_url, req.get_header("Authorization"), cmd))
        return Resp({"result": "OK" if cmd[0] == "SET" else "v"} if cmd[1] != "bad" else {"error": "ERR"})

    monkeypatch.setattr(rollback.urllib.request, "urlopen", fake_urlopen)
    c = rollback.UpstashREST("https://x.upstash.io/", "tok")
    assert c.set("champion", "{}") == "OK" and c.get("champion") == "v"
    assert seen[0] == ("https://x.upstash.io", "Bearer tok", ["SET", "champion", "{}"])
    with pytest.raises(RuntimeError):
        c.get("bad")


# ---------------------------------------------------------------- retrain.yml
def test_retrain_workflow_wiring():
    wf = yaml.safe_load((ROOT / ".github/workflows/retrain.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    assert on["repository_dispatch"]["types"] == ["drift-alert"] and "workflow_dispatch" in on
    assert wf["concurrency"]["cancel-in-progress"] is False
    steps = {s.get("name", s.get("uses", "")): s for s in wf["jobs"]["loop"]["steps"]}
    text = (ROOT / ".github/workflows/retrain.yml").read_text(encoding="utf-8")
    assert "python -m src.retrain --batch data/drift/feedback_train.parquet --out reports/retrain.json" in text
    assert "python -m src.promote --out reports/promotion.json" in text
    assert "python scripts/canary.py --url \"$APP_URL\" --n 100" in text
    assert steps["Roll back (canary failed)"]["if"] == "steps.canary.outputs.passed == 'false'"
    assert "python -m src.rollback" in steps["Roll back (canary failed)"]["run"]
    assert "--no-tag-previous" in steps["Drill: force the bad version into production"]["run"]


def test_dispatcher_event_matches_the_workflow_trigger():
    disp = (ROOT / "monitoring/dispatcher/dispatcher.py")
    if not disp.exists():
        pytest.skip("monitoring not merged on this branch")
    assert 'EVENT_TYPE = "drift-alert"' in disp.read_text(encoding="utf-8")
