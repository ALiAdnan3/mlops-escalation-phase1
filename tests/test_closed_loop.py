"""Closed-loop pieces: promotion policy, drift detection, drift simulation, batch validation."""
import random

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.labels import add_labels, load_label_config
from src.monitoring.drift import COLUMNS, compute_drift
from src.monitoring.simulate import shift_query, shifted_split
from src.registry import promote
from src.retraining.retrain import validate_batch

CHAMP = {"test": {"f1": 0.98, "pr_auc": 0.99, "intent_hit_at_1": 0.90}, "shifted": {"f1": 0.72}}


def test_first_version_is_always_promoted():
    assert promote.decide(CHAMP, None, 0.005)[0]


def test_better_on_shift_and_not_worse_on_test_is_promoted():
    chal = {"test": {"f1": 0.978, "pr_auc": 0.99, "intent_hit_at_1": 0.90}, "shifted": {"f1": 0.90}}
    ok, reasons = promote.decide(chal, CHAMP, 0.005)
    assert ok and any("shifted" in r for r in reasons)


def test_regression_on_clean_test_is_rejected_even_if_shift_improves():
    chal = {"test": {"f1": 0.95, "pr_auc": 0.99, "intent_hit_at_1": 0.90}, "shifted": {"f1": 0.95}}
    assert not promote.decide(chal, CHAMP, 0.005)[0]


def test_no_gain_on_shift_is_rejected():
    chal = {"test": dict(CHAMP["test"]), "shifted": {"f1": 0.72}}
    assert not promote.decide(chal, CHAMP, 0.005)[0]


def test_metric_tags_round_trip():
    tags = promote.metrics_to_tags(CHAMP)
    back = promote.tags_to_metrics({**tags, "promotion": "promoted", "git_sha": "abc"})
    assert back["test"]["intent_hit_at_1"] == pytest.approx(0.90) and back["shifted"]["f1"] == pytest.approx(0.72)


def test_shift_is_deterministic_and_changes_text():
    a = shift_query("I want to cancel my order please", random.Random(1))
    assert a == shift_query("I want to cancel my order please", random.Random(1))
    assert a != "I want to cancel my order please" and "{{" not in shift_query("order {{Order Number}}", random.Random(2))


def test_shifted_split_keeps_labels():
    df = pd.DataFrame({"query": ["please help me", "talk to a human"], "intent": ["a", "b"], "label_escalate": [0, 1]})
    out = shifted_split(df, "test")
    assert out["label_escalate"].tolist() == [0, 1] and out["intent"].tolist() == ["a", "b"]


@pytest.fixture
def labels_and_intents():
    cfg = load_label_config("configs/labels.yaml")
    intents = set(yaml.safe_load(open("configs/schema.yaml", encoding="utf-8"))["intents"])
    return cfg, intents


def good_batch(cfg):
    df = pd.DataFrame({"query": ["hey wanna cancel ordr", "i ned a human asap"],
                       "intent": ["cancel_order", "contact_human_agent"]})
    return add_labels(df, cfg)


def test_valid_batch_passes(labels_and_intents):
    cfg, intents = labels_and_intents
    validate_batch(good_batch(cfg), cfg, intents)


@pytest.mark.parametrize("corrupt, message", [
    (lambda b: b.assign(intent=["cancel_order", "made_up_intent"]), "unknown intents"),
    (lambda b: b.assign(label_escalate=[1, 1]), "disagree"),
    (lambda b: b.assign(query=["", "x"]), "empty"),
    (lambda b: b.drop(columns="label_rule"), "missing columns"),
])
def test_bad_batch_is_refused(labels_and_intents, corrupt, message):
    cfg, intents = labels_and_intents
    with pytest.raises(ValueError, match=message):
        validate_batch(corrupt(good_batch(cfg)), cfg, intents)


def frame(rng, n, shift=0.0):
    return pd.DataFrame({c: rng.normal(shift, 1, n) for c in COLUMNS})


def test_no_drift_on_same_distribution():
    rng = np.random.default_rng(0)
    assert not compute_drift(frame(rng, 2000), frame(rng, 200), drift_share=0.5)["detected"]


def test_drift_detected_on_shifted_distribution(tmp_path):
    rng = np.random.default_rng(0)
    result = compute_drift(frame(rng, 2000), frame(rng, 200, shift=1.5), 0.5, html_path=tmp_path / "r.html")
    assert result["detected"] and result["drift_share"] == 1.0 and (tmp_path / "r.html").exists()
    assert set(result["columns"]) == set(COLUMNS)


def test_non_numeric_test_tags_are_ignored():
    # regression: a "test_md5"-style tag used to crash float() when re-registering against an existing champion
    assert promote.tags_to_metrics({"test_f1": "0.9", "test_md5": "a1b2c3"}) == {"test": {"f1": 0.9}}


def test_drift_window_skips_half_written_lines(tmp_path):
    import json

    from src.monitoring.drift import read_window
    rec = {c: 0.5 for c in COLUMNS} | {"model_version": "v2", "ts": 1.0}
    log = tmp_path / "p.jsonl"
    log.write_text("\n".join([json.dumps(rec)] * 3 + [json.dumps(rec | {"model_version": "v1"}), '{"top1": 0.']),
                   encoding="utf-8")
    assert len(read_window(log, "v2", window=10)) == 3


class FakeVersion:
    def __init__(self, batches):
        self.tags = {"batches": batches} if batches else {}


class FakeClient:
    def __init__(self, versions):
        self.versions = versions

    def search_model_versions(self, _filter):
        return self.versions


def bare_worker(tmp_path, versions, files):
    """Worker without __init__ (no registry, no data): only the retrain bookkeeping is exercised."""
    import threading

    from src.retraining.service import Worker, WorkerSettings
    for f in files:
        (tmp_path / f).write_bytes(b"x")
    w = Worker.__new__(Worker)
    w.s = WorkerSettings(batches_dir=str(tmp_path), retrain_cooldown_s=0)
    w.name, w.client = "escalation-model", FakeClient(versions)
    w._job_lock, w.last_retrain_finished = threading.Lock(), 0.0
    w._retrain_job = lambda *a: None              # never actually train; the lock stays held like a real run
    return w


def test_batches_used_by_rejected_versions_count_as_seen(tmp_path):
    w = bare_worker(tmp_path, [FakeVersion("b1.parquet"), FakeVersion(""), FakeVersion("b2.parquet")],
                    ["b1.parquet", "b2.parquet", "b3.parquet"])
    assert w.unseen_batches() == ["b3.parquet"]


def test_drift_alert_without_new_batch_does_not_retrain(tmp_path):
    w = bare_worker(tmp_path, [FakeVersion("b1.parquet")], ["b1.parquet"])
    started, reason = w.start_retrain("drift-alert")
    assert not started and "no labelled batch" in reason and not w._job_lock.locked()


def test_single_flight_is_atomic(tmp_path):
    w = bare_worker(tmp_path, [], ["b1.parquet"])
    assert w.start_retrain("drift-alert")[0]
    assert w.start_retrain("drift-alert") == (False, "a retraining run is already in progress")


# ---------------------------------------------------------------- gate step + Airflow relay (D43)
class GateClient:
    """Just enough of MlflowClient for retrain.gate: one champion (v1), one retrained version (v2)."""

    def __init__(self, metrics):
        from types import SimpleNamespace as NS
        self.NS, self.metrics = NS, metrics
        self.aliases, self.tags, self.trained_against = {"champion": "1"}, {}, "1"

    def get_model_version(self, name, version):
        return self.NS(run_id="run-2", version=version, tags=dict(self.tags))

    def get_run(self, run_id):
        return self.NS(data=self.NS(metrics=self.metrics, params={"champion_version": self.trained_against}))

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise KeyError(alias)
        return self.NS(version=self.aliases[alias])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, name, version, key, value):
        self.tags[key] = value


def retrain_run_metrics(chal_shifted_f1):
    m = {}
    for who, shifted in (("champion", 0.72), ("challenger", chal_shifted_f1)):
        m |= {f"{who}_test_f1": 0.98, f"{who}_test_pr_auc": 0.99, f"{who}_test_intent_hit_at_1": 0.90,
              f"{who}_shifted_f1": shifted}
    return m


def test_gate_promotes_a_better_challenger_from_logged_scores():
    from src.retraining.retrain import gate
    c = GateClient(retrain_run_metrics(0.85))
    ok, _ = gate(c, "escalation-model", "2", 0.005)
    assert ok and c.aliases["champion"] == "2" and c.aliases["previous"] == "1" and c.tags["promotion"] == "promoted"


def test_gate_parks_a_challenger_that_does_not_help():
    from src.retraining.retrain import gate
    c = GateClient(retrain_run_metrics(0.70))
    ok, _ = gate(c, "escalation-model", "2", 0.005)
    assert not ok and c.aliases == {"champion": "1", "challenger": "2"} and c.tags["promotion"] == "rejected"


def test_drift_alert_is_relayed_to_airflow(monkeypatch, tmp_path):
    import httpx

    from src.retraining import service as worker_mod
    calls = []

    def handler(request):
        calls.append((request.url.path, request.headers.get("authorization")))
        if request.url.path == "/auth/token":
            return httpx.Response(201, json={"access_token": "jwt"})
        return httpx.Response(200, json={"dag_run_id": "manual__1"})

    real_client = httpx.Client
    monkeypatch.setattr(worker_mod.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    w = bare_worker(tmp_path, [], [])
    w.s = worker_mod.WorkerSettings(airflow_url="http://airflow:8080")
    assert w.trigger_airflow({"trigger": "drift-alert"}) == "manual__1"
    assert calls == [("/auth/token", None), ("/api/v2/dags/escalation_retrain/dagRuns", "Bearer jwt")]


def test_gate_is_idempotent_on_retry():
    from src.retraining.retrain import gate
    c = GateClient(retrain_run_metrics(0.85))
    assert gate(c, "escalation-model", "2", 0.005)[0]
    c.aliases["champion"] = "1"                       # if it re-decided, it would promote again
    ok, reasons = gate(c, "escalation-model", "2", 0.005)
    assert ok and reasons == ["already decided: promoted"] and c.aliases["champion"] == "1"


def test_gate_refuses_when_the_champion_moved_since_training():
    from src.retraining.retrain import gate
    c = GateClient(retrain_run_metrics(0.85))
    c.trained_against = "0"                           # e.g. a rollback happened while training
    with pytest.raises(ValueError, match="compared with v0"):
        gate(c, "escalation-model", "2", 0.005)
    assert c.aliases == {"champion": "1"}


def test_cancelled_trial_call_does_not_wedge_the_breaker(monkeypatch):
    import asyncio

    from src.common import resilience
    from src.serving import llm
    from src.serving.settings import Settings
    now = [0.0]
    monkeypatch.setattr(resilience.time, "monotonic", lambda: now[0])
    b = resilience.CircuitBreaker("t", failure_threshold=1, reset_timeout_s=10)
    monkeypatch.setattr(llm, "breaker", b)
    b.record_failure()
    now[0] = 10                                       # half-open: the next call is the trial

    async def cancelled(*_):
        raise asyncio.CancelledError
    monkeypatch.setattr(llm, "_post", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(llm.complete(Settings(llm_enabled=True), [{"role": "user", "content": "q"}]))
    now[0] = 20
    assert b.allow()                                  # the trial slot was released (back to open, then half-open)
