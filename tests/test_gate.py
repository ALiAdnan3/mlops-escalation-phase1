"""src/gate.py: pass, fail and error on a tiny retrieval head with its own data directory."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

from src import gate
from src.baseline import data_version
from src.model import RetrievalEscalationModel

EMBED = {"hf_id": "tiny/enc", "revision": "0" * 40, "query_prefix": "q: ", "max_seq_length": 32}
TOL = {"f1": 0.005, "recall_R2": 0.01, "pr_auc": 0.005}


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture()
def world(tmp_path):
    import joblib

    rng = np.random.default_rng(0)
    emb = _unit(rng, 200)
    y = (emb[:, 0] > 0).astype(int)
    queries = [f"query number {i}" for i in range(200)]
    frame = pd.DataFrame({"query": queries, "label_escalate": y, "label_rule": np.where(y == 1, "R2", "R0")})

    proc, feat = tmp_path / "proc", tmp_path / "feat"
    (feat / "tiny").mkdir(parents=True)
    proc.mkdir()
    for s in gate.DATA_FILES:
        frame.to_parquet(proc / f"{s}.parquet")
    (feat / "meta.json").write_text("{}")
    np.save(feat / "tiny" / "queries_test.npy", emb)

    head = RetrievalEscalationModel(None, 0.5, _unit(rng, 12), np.array(["a", "b", "c"] * 4), EMBED, "retr+emb", 3)
    head.classifier = LogisticRegression(C=100, max_iter=2000).fit(head.features(queries, emb), y)
    joblib.dump(head, tmp_path / "head.joblib")

    params = {"features": {"splits_dir": str(proc), "output_dir": str(feat), "max_seq_length": 32,
                           "embedding_models": {"tiny": {"hf_id": "tiny/enc", "revision": "0" * 40,
                                                         "query_prefix": "q: "}}}}
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    files = [proc / f"{s}.parquet" for s in gate.DATA_FILES] + [feat / "meta.json"]
    bench = {"version": "5", "data_version": data_version(files), "tolerances": TOL,
             "test": {"f1": 0.95, "recall_R2": 0.95, "pr_auc": 0.98}}
    (tmp_path / "bench.json").write_text(json.dumps(bench))
    return tmp_path


def _run(w, candidate="head.joblib", bench="bench.json"):
    out = w / "out" / "gate.json"
    code = gate.main(["--candidate", str(w / candidate), "--benchmark", str(w / bench), "--out", str(out),
                      "--params", str(w / "params.yaml")])
    return code, json.loads(out.read_text())


def test_good_head_passes(world, capsys):
    code, rep = _run(world)
    assert code == 0 and rep["passed"] and {c["metric"] for c in rep["checks"]} == set(TOL)
    printed = capsys.readouterr().out
    assert "gate: PASSED" in printed and "STUB" not in printed and "stub" not in rep


def test_degraded_head_fails(world, capsys):
    import joblib

    head = joblib.load(world / "head.joblib")
    head.threshold = 0.999999                      # catches almost nothing
    joblib.dump(head, world / "bad.joblib")
    code, rep = _run(world, candidate="bad.joblib")
    assert code == 1 and not rep["passed"]
    assert not next(c for c in rep["checks"] if c["metric"] == "recall_R2")["passed"]
    assert "gate: FAILED" in capsys.readouterr().out


def test_compare_boundary_and_nan():
    bench = {"test": {"f1": 0.98}, "tolerances": {"f1": 0.005}}
    assert gate.compare({"f1": 0.975}, bench)[0]["passed"]
    assert not gate.compare({"f1": 0.9749}, bench)[0]["passed"]
    assert not gate.compare({"f1": float("nan")}, bench)[0]["passed"]
    with pytest.raises(gate.GateError):
        gate.compare({"f1": 1.0}, {"test": {}, "tolerances": {}})


@pytest.mark.parametrize("breakage", ["candidate", "data", "revision", "cache", "corrupt"])
def test_errors_are_exit_2_never_a_pass(world, breakage):
    candidate = "head.joblib"
    if breakage == "candidate":
        candidate = "nope.joblib"
    elif breakage == "data":
        (world / "feat" / "meta.json").write_text('{"changed": true}')
    elif breakage == "revision":
        p = yaml.safe_load((world / "params.yaml").read_text())
        p["features"]["embedding_models"]["tiny"]["revision"] = "1" * 40
        (world / "params.yaml").write_text(yaml.safe_dump(p))
    elif breakage == "cache":
        np.save(world / "feat" / "tiny" / "queries_test.npy", np.zeros((3, 8), dtype=np.float32))
    else:
        (world / "head.joblib").write_bytes(b"not a pickle")
    code, rep = _run(world, candidate=candidate)
    assert code == 2 and rep["passed"] is False and rep["error"]
