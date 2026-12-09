"""src/promote.py: the rule, and promotion/rejection on a local sqlite registry with a fake Redis."""
import json

import numpy as np
import pandas as pd
import pytest

from src import promote, rollback

RULE = {"max_f1_drop": 0.005, "max_recall_r2_drop": 0.01, "min_drift_f1_gain": 0.01}
NAME = "escalation-model"


def _m(clean_f1=0.98, r2=0.97, drift_f1=0.89):
    return {"clean": {"f1": clean_f1, "recall_R2": r2}, "drift": {"f1": drift_f1}}


@pytest.mark.parametrize("challenger, failed", [
    (_m(drift_f1=0.93), []),
    (_m(clean_f1=0.975, r2=0.96, drift_f1=0.90), []),                    # exactly on all three limits
    (_m(clean_f1=0.9749, drift_f1=0.93), ["clean_f1"]),
    (_m(r2=0.9599, drift_f1=0.93), ["clean_recall_R2"]),
    (_m(drift_f1=0.8999), ["drift_f1"]),
    (_m(drift_f1=float("nan")), ["drift_f1"]),
])
def test_rule(challenger, failed):
    assert [c["check"] for c in promote.decide(_m(), challenger, RULE) if not c["passed"]] == failed


class _Head:
    """Predicts the 'p' column carried by the embedding; `skill` = share of rows it gets right."""
    embed = {"hf_id": "tiny/enc"}
    threshold = 0.5

    def __init__(self, skill):
        self.skill = skill

    def predict_proba(self, queries, emb):
        y = np.asarray(emb)[:, 0]
        wrong = np.arange(len(y)) % 20 >= round(self.skill * 20)
        p = np.where(wrong, 1 - y, y) * 0.8 + 0.1
        return np.column_stack([1 - p, p])


def _frame(n=80):
    y = (np.arange(n) % 4 < 2).astype(int)
    return pd.DataFrame({"query": [f"q{i}" for i in range(n)], "label_escalate": y,
                         "label_rule": np.where(y == 1, "R2", "R0")})


class _Redis:
    def __init__(self, value=None, fail=False):
        self.value, self.fail = value, fail

    def get(self, key):
        return self.value

    def set(self, key, value):
        if self.fail:
            self.fail = False                      # the restore attempt after the failure succeeds
            raise OSError("boom")
        self.value = value


@pytest.fixture()
def registry(tmp_path):
    """champion = v1 (Production), challenger = v2 (Staging)."""
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'r.db').as_posix()}",
                          registry_uri=f"sqlite:///{(tmp_path / 'r.db').as_posix()}")
    client.create_registered_model(NAME)
    for v, stage, alias in ((1, "Production", "champion"), (2, "Staging", "challenger")):
        client.create_model_version(NAME, source=(tmp_path / f"v{v}").as_uri())
        client.transition_model_version_stage(NAME, str(v), stage=stage)
        client.set_registered_model_alias(NAME, alias, str(v))
    assert mlflow
    return client


def _run(client, redis, challenger_skill=1.0, champion_skill=0.8, **kw):
    heads = {"1": _Head(champion_skill), "2": _Head(challenger_skill)}
    frame = _frame()
    emb = frame[["label_escalate"]].to_numpy(dtype=float)
    return promote.promote(client, redis, NAME, RULE, frame, frame, clean_emb=lambda h: emb,
                           embed=lambda h, q: emb, load=lambda name, v: heads[v], **kw)


def _state(client):
    alias = {a: promote.alias_version(client, NAME, a) for a in ("champion", "challenger")}
    return alias | {v: client.get_model_version(NAME, v).current_stage for v in ("1", "2")}


UNTOUCHED = {"champion": "1", "challenger": "2", "1": "Production", "2": "Staging"}
V1 = json.dumps({"version": "1"})


def test_better_challenger_is_promoted_and_can_be_rolled_back(registry):
    redis = _Redis(V1)
    report = _run(registry, redis)
    assert report["status"] == "promoted" and all(c["passed"] for c in report["checks"])
    assert _state(registry) == {"champion": "2", "challenger": None, "1": "Archived", "2": "Production"}
    record = json.loads(redis.value)
    assert record["version"] == "2" and record["artifact_uri"] == f"models:/{NAME}/2" and record["updated_at"]
    # B's rollback must find the champion we just replaced
    assert rollback.rollback(registry, redis, NAME, reason="canary")["to_version"] == "1"
    assert json.loads(redis.value)["version"] == "1"


def test_worse_challenger_is_rejected_and_production_is_untouched(registry):
    redis = _Redis(V1)
    report = _run(registry, redis, challenger_skill=0.8)
    assert report["status"] == "rejected"
    assert _state(registry) == {"champion": "1", "challenger": None, "1": "Production", "2": "Archived"}
    assert "drift_f1" in registry.get_model_version(NAME, "2").tags["rejected"]
    assert redis.value == V1
    assert rollback.rollback(registry, redis, NAME)["status"] == "nothing_to_roll_back"


def test_dry_run_changes_nothing(registry):
    assert _run(registry, None, dry_run=True)["status"] == "promoted"
    assert _state(registry) == UNTOUCHED


def test_empty_redis_is_allowed(registry):
    redis = _Redis(None)
    assert _run(registry, redis)["status"] == "promoted" and json.loads(redis.value)["version"] == "2"


def test_failed_redis_write_restores_the_registry(registry):
    redis = _Redis(V1, fail=True)
    with pytest.raises(promote.PromoteError, match="registry restored"):
        _run(registry, redis)
    assert _state(registry) == UNTOUCHED and redis.value == V1


@pytest.mark.parametrize("case", ["redis_disagrees", "no_redis", "no_challenger", "rejected_before"])
def test_refusals_change_nothing(registry, case):
    redis = _Redis(json.dumps({"version": "7"}) if case == "redis_disagrees" else V1)
    if case == "no_redis":
        redis = None
    elif case == "no_challenger":
        registry.delete_registered_model_alias(NAME, "challenger")
    elif case == "rejected_before":
        registry.set_model_version_tag(NAME, "2", "rejected", "earlier")
    before = _state(registry)
    with pytest.raises(promote.PromoteError):
        _run(registry, redis)
    assert _state(registry) == before


def test_cli_error_is_exit_2_with_a_report(tmp_path):
    out = tmp_path / "p.json"
    assert promote.main(["--out", str(out), "--params", str(tmp_path / "missing.yaml")]) == 2
    assert json.loads(out.read_text())["status"] == "error"
