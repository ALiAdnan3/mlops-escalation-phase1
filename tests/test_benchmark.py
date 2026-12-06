import json

import pytest

from src.benchmark import TOLERANCES, build_benchmark, main

METRICS = {"run_name": "r", "run_id": "abc", "data_version": "dv", "threshold": 0.4,
           "val": {"f1": 0.98, "precision": 0.98, "recall": 0.98, "pr_auc": 0.99,
                   "recall_R1": 0.99, "recall_R2": 0.98, "recall_R3": 0.97},
           "test": {"f1": 0.97, "precision": 0.97, "recall": 0.97, "pr_auc": 0.99,
                    "recall_R1": 0.99, "recall_R2": 0.98, "recall_R3": 0.97}}
REGISTRY = {"registered_model": "escalation-model", "version": 4, "run_id": "abc"}


def test_build_benchmark_shape():
    b = build_benchmark(METRICS, REGISTRY)
    assert b["version"] == "4" and b["test"]["f1"] == 0.97 and b["tolerances"] == TOLERANCES
    assert set(b) == {"schema", "registered_model", "version", "run_id", "run_name", "data_version",
                      "threshold", "val", "test", "tolerances"}


def test_run_mismatch_is_an_error():
    with pytest.raises(ValueError):
        build_benchmark(METRICS, {**REGISTRY, "run_id": "other"})


def test_cli_writes_file_and_exit_codes(tmp_path):
    m, r, o = tmp_path / "m.json", tmp_path / "r.json", tmp_path / "b" / "p.json"
    m.write_text(json.dumps(METRICS))
    r.write_text(json.dumps(REGISTRY))
    assert main(["--metrics", str(m), "--registry", str(r), "--out", str(o)]) == 0
    assert json.loads(o.read_text())["run_id"] == "abc"
    assert main(["--metrics", str(tmp_path / "none.json"), "--registry", str(r), "--out", str(o)]) == 2
