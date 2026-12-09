"""src/retrain.py on a tiny world: fitting, leak guards, and registration in a local sqlite registry."""
import numpy as np
import pandas as pd
import pytest

from src import retrain
from src.modeling import FeatureStore

SPEC = {"kind": "features", "model": "tiny", "kb": 5, "feature_set": "retr+emb",
        "clf": {"type": "hgb", "max_leaf_nodes": 7, "max_iter": 20}}
CFG = {"class_weight": "balanced", "threshold_tol": 0.002}
EMBED = {"hf_id": "tiny/enc", "revision": "0" * 40, "query_prefix": "", "max_seq_length": 16}


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _frame(start, n):
    ids = np.arange(start, start + n)
    return pd.DataFrame({"row_id": ids, "query": [f"query {i}" for i in ids], "group_id": ids,
                         "label_escalate": (ids % 4 == 0).astype(int),
                         "label_rule": np.where(ids % 4 == 0, "R1", "R0")})


def _vectors(df):
    """Embeddings that carry the label in the first axis, deterministic per row."""
    out = np.vstack([_unit(np.random.default_rng(int(r)), 1) for r in df["row_id"]])
    out[:, 0] += np.where(df["label_escalate"].to_numpy() == 1, 2.0, -2.0)
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture()
def world():
    splits = {"train": _frame(0, 120), "val": _frame(1000, 60), "test": _frame(2000, 60)}
    batch, tune = _frame(3000, 40), _frame(4000, 40)
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"kb_id": [f"kb{i}" for i in range(15)], "intent": ["a", "b", "c"] * 5, "row_id": np.arange(15)})
    data = {s: _vectors(df) for s, df in splits.items()} | {"pool": _unit(rng, 15), "pool_table": pool}
    kb = pool.assign(text=[f"answer {i}" for i in range(15)])
    store = FeatureStore(splits, kb, None, 0, top_k=3, loader=lambda m: data)
    lookup = {q: v for df in (batch, tune, *splits.values()) for q, v in zip(df["query"], _vectors(df))}
    return {"store": store, "batch": batch, "tune": tune, "texts": dict(zip(kb["row_id"], kb["text"])),
            "embed": lambda qs: np.vstack([lookup[q] for q in qs])}


def _fit(w, batch=None, tune=None, spec=SPEC):
    return retrain.fit_challenger(spec, CFG, 0, w["store"], w["batch"] if batch is None else batch,
                                  w["tune"] if tune is None else tune, EMBED, w["texts"], embed=w["embed"])


def test_fit_returns_a_servable_head(world):
    model, metrics = _fit(world)
    assert model.kb_texts and len(model.kb_ids) == 15 and 0 < model.threshold < 1
    assert set(metrics) == {"feedback_val", "val_unseen"} and metrics["val_unseen"]["f1"] > 0.9
    out = model.score_batch(["query 3000"], world["embed"](["query 3000"]))[0]
    assert out["escalate"] is True


def test_val_rows_copied_into_the_batch_are_not_scored(world, monkeypatch):
    val = world["store"].splits["val"]
    batch = val.head(30).assign(query=[f"drifted {i}" for i in range(30)])
    drifted = dict(zip(batch["query"], _vectors(batch)))
    base = world["embed"]
    world["embed"] = lambda qs: np.vstack([drifted[q] if q in drifted else base([q])[0] for q in qs])
    seen = []
    real = retrain.score_split
    monkeypatch.setattr(retrain, "score_split", lambda df, p, t: (seen.append(set(df["row_id"])), real(df, p, t))[1])
    _fit(world, batch=batch)
    assert seen[-1] == set(val["row_id"]) - set(batch["row_id"])


@pytest.mark.parametrize("case", ["test_rows", "train_rows", "overlap", "one_class", "columns", "kind"])
def test_leaky_or_unusable_batches_are_refused(world, case):
    kwargs = {}
    if case == "test_rows":
        kwargs["batch"] = pd.concat([world["batch"], world["store"].splits["test"].head(1)])
    elif case == "train_rows":
        kwargs["tune"] = pd.concat([world["tune"], world["store"].splits["train"].head(1)])
    elif case == "overlap":
        kwargs["tune"] = world["batch"]
    elif case == "one_class":
        kwargs["batch"] = world["batch"][world["batch"]["label_escalate"] == 0]
    elif case == "columns":
        kwargs["batch"] = world["batch"].drop(columns=["label_rule"])
    else:
        kwargs["spec"] = {"kind": "tfidf"}
    with pytest.raises(retrain.RetrainError):
        _fit(world, **kwargs)


def test_register_sets_challenger_and_leaves_champion_alone(world, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    from serving.head import HEAD_FILE

    assert retrain.HEAD_FILE == HEAD_FILE
    monkeypatch.chdir(tmp_path)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'registry.db').as_posix()}")
    try:
        mlflow.set_experiment("t")
        client = MlflowClient()
        model, metrics = _fit(world)
        probe = world["store"].splits["val"]["query"].head(8).tolist()

        def register():
            return retrain.register_challenger(model, client, "escalation-model", "retrain-test", {"batch_rows": 40},
                                               metrics, {"data_version": "abc"}, probe, world["embed"](probe))

        first = register()
        client.set_registered_model_alias("escalation-model", "champion", first["version"])
        client.transition_model_version_stage("escalation-model", first["version"], stage="Production")
        client.delete_registered_model_alias("escalation-model", "challenger")
        second, third = register(), register()
    finally:
        mlflow.set_tracking_uri(previous_uri)

    version = lambda v: client.get_model_version("escalation-model", v)
    assert str(client.get_model_version_by_alias("escalation-model", "champion").version) == first["version"]
    assert str(client.get_model_version_by_alias("escalation-model", "challenger").version) == third["version"]
    assert version(first["version"]).current_stage == "Production"
    assert version(second["version"]).current_stage == "Archived"
    assert "superseded" in version(second["version"]).tags["rejected"]
    assert version(third["version"]).current_stage == "Staging"
    assert version(third["version"]).tags["data_version"] == "abc"
    assert third["replaced_challenger"] == second["version"] and third["champion_version"] == first["version"]


def test_weak_drill_model_is_unrecoverable_by_rollback(world, tmp_path, monkeypatch):
    """Forced into production as in retrain.yml's drill, then rolled back to the real champion."""
    import json

    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    from src import rollback, weak_model

    class Redis(dict):
        def set(self, k, v):
            self[k] = v

    monkeypatch.chdir(tmp_path)
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'registry.db').as_posix()}")
    try:
        mlflow.set_experiment("t")
        client = MlflowClient()
        good, metrics = _fit(world)
        probe = world["store"].splits["val"]["query"].head(8).tolist()
        champ = retrain.register_challenger(good, client, "escalation-model", "good", {}, metrics, {}, probe,
                                            world["embed"](probe))["version"]
        client.delete_registered_model_alias("escalation-model", "challenger")
        client.set_registered_model_alias("escalation-model", "champion", champ)
        client.transition_model_version_stage("escalation-model", champ, stage="Production")

        weak, scores = weak_model.fit_weak(SPEC, CFG, 0, world["store"], EMBED, world["texts"])
        bad = weak_model.register_weak(weak, client, "escalation-model", scores, "abc", probe,
                                       world["embed"](probe))["version"]
        registered = client.get_model_version("escalation-model", bad)
        redis = Redis()
        assert str(client.get_model_version_by_alias("escalation-model", "champion").version) == champ
        assert registered.current_stage == "None" and not registered.aliases and "rejected" in registered.tags
        assert scores["val"]["f1"] < metrics["val_unseen"]["f1"] - 0.2

        rollback.rollback(client, redis, "escalation-model", to_version=bad, tag_previous=False)
        assert json.loads(redis["champion"])["version"] == bad
        assert rollback.rollback(client, redis, "escalation-model")["to_version"] == champ
        assert rollback.rollback(client, redis, "escalation-model")["status"] == "nothing_to_roll_back"
    finally:
        mlflow.set_tracking_uri(previous_uri)
