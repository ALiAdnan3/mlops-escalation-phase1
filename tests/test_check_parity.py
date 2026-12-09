"""scripts/check_parity.py: run_checks logic and the CLI end to end on a tiny model."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(Path(__file__).parent))     # onnx_fixtures.py sits next to this file
_spec = importlib.util.spec_from_file_location("check_parity", ROOT / "scripts" / "check_parity.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


class _Toy:
    threshold = 0.5

    def __init__(self, w):
        self.w = w

    def predict_proba(self, queries, emb):
        p = 1 / (1 + np.exp(-(np.atleast_2d(emb) @ self.w) * 4))
        return np.column_stack([1 - p, p])

    def top_matches(self, emb, n=3):
        return [[{"kb_id": f"k{int(np.argmax(e))}"}] for e in np.atleast_2d(emb)]


def _unit(rng, n, d=16):
    x = rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_f1_score():
    assert cp.f1_score(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1])) == 0.5
    assert cp.f1_score(np.array([0, 0]), np.array([0, 0])) == 0.0


def test_run_checks_pass_on_tiny_noise_and_fail_on_shuffled():
    rng = np.random.default_rng(0)
    w, a = rng.normal(size=16), _unit(rng, 200)
    qs = [str(i) for i in range(200)]
    noisy = a + rng.normal(0, 1e-5, a.shape).astype(np.float32)
    ok = cp.run_checks(_Toy(w), qs, noisy, a)
    assert all(ok["checks"].values()) and ok["cosine_min"] > 0.9999 and ok["top1_kb_agreement"] > 0.99
    bad = cp.run_checks(_Toy(w), qs, a[::-1].copy(), a)
    assert not bad["checks"]["cosine"] and not bad["checks"]["decision"]


def test_run_checks_reports_probability_differences_without_failing_on_them():
    rng = np.random.default_rng(1)
    w, a = rng.normal(size=16), _unit(rng, 100)
    shifted = a + 0.05 * _unit(rng, 100)
    r = cp.run_checks(_Toy(w), [str(i) for i in range(100)], shifted, a, min_cos=0.0, min_agree=0.0)
    assert r["prob_max_abs_diff"] > 0.02 and r["prob_share_over_0_02"] > 0
    assert set(r["checks"]) == {"cosine", "decision"} and all(r["checks"].values())


def test_quality_checks_fail_below_benchmark_minus_tolerance():
    rng = np.random.default_rng(2)
    w, a = rng.normal(size=16), _unit(rng, 100)
    model, qs = _Toy(w), [str(i) for i in range(100)]
    y = (model.predict_proba(qs, a)[:, 1] >= 0.5).astype(int)       # the model is perfect on these labels
    rules = np.where(y == 1, "R2", "R0")
    bench = {"test": {"f1": 1.0, "recall_R2": 1.0, "pr_auc": 1.0},
             "tolerances": {"f1": 0.005, "recall_R2": 0.01, "pr_auc": 0.005}}
    report, ok = cp.quality_checks(model, qs, a, y, rules, bench)
    assert all(ok.values()) and report["f1"]["value"] == 1.0
    _, bad = cp.quality_checks(model, qs, -a, y, rules, bench)        # every decision inverted
    assert not any(bad.values())


# ---------------------------------------------------------------- CLI end to end
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    for m in ("torch", "transformers", "onnx", "onnxscript", "onnxruntime", "tokenizers", "joblib", "yaml",
              "sklearn", "pyarrow"):
        pytest.importorskip(m)
    import joblib
    import onnx_fixtures as fx
    import yaml
    from sklearn.linear_model import LogisticRegression
    from src.model import RetrievalEscalationModel

    root = tmp_path_factory.mktemp("world")
    assets = root / "assets"
    tmodel, meta = fx.build_assets(assets)
    rng = np.random.default_rng(0)
    words = fx.WORDS
    qs = [" ".join(rng.choice(words, size=int(rng.integers(2, 9)))) for _ in range(120)]
    cached = fx.load_export_module().torch_reference(tmodel, assets / "tokenizer.json", qs, 32, fx.PREFIX)
    kb = _unit(rng, 15)
    embed = {"hf_id": "tiny/bert", "revision": "0" * 40, "query_prefix": fx.PREFIX, "max_seq_length": 32}
    head = RetrievalEscalationModel(None, 0.5, kb, np.array(["a", "b", "c"] * 5), embed, "retr+emb", 3,
                                    kb_ids=[f"kb{i}" for i in range(15)], kb_texts=[f"t{i}" for i in range(15)])
    X = head.features(qs, cached)
    y = (X[:, 0] > np.median(X[:, 0])).astype(int)
    head.classifier = LogisticRegression(max_iter=1000).fit(X, y)
    pred = (head.predict_proba(qs, cached)[:, 1] >= 0.5).astype(int)
    f1 = cp.f1_score(y, pred)

    (root / "feat" / "tiny").mkdir(parents=True)
    np.save(root / "feat" / "tiny" / "queries_val.npy", cached)
    (root / "proc").mkdir()
    frame = pd.DataFrame({"query": qs, "label_escalate": y, "label_rule": np.where(y == 1, "R2", "R0")})
    frame.to_parquet(root / "proc" / "val.parquet")
    frame.to_parquet(root / "proc" / "test.parquet")
    from src.metrics import escalation_metrics
    m = escalation_metrics(y, pred, head.predict_proba(qs, cached)[:, 1])
    (root / "bench.json").write_text(json.dumps({
        "test": {"f1": m["f1"], "pr_auc": m["pr_auc"], "recall_R2": float(pred[y == 1].mean())},
        "tolerances": {"f1": 0.005, "recall_R2": 0.01, "pr_auc": 0.005}}))
    joblib.dump(head, root / "head.joblib")
    (root / "metrics.json").write_text(json.dumps({"val": {"f1": f1}}))
    params = {"features": {"output_dir": str(root / "feat"), "splits_dir": str(root / "proc"),
                           "embedding_models": {"tiny": {"hf_id": "tiny/bert"}}},
              "evaluate": {"metrics": str(root / "metrics.json")}, "register": {"model": str(root / "head.joblib")}}
    (root / "params.yaml").write_text(yaml.safe_dump(params))
    return root


def _args(w, **over):
    a = {"--params": str(w / "params.yaml"), "--assets": str(w / "assets"),
         "--benchmark": str(w / "bench.json")}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def test_cli_passes_and_writes_report(world, tmp_path, capsys):
    out = tmp_path / "parity.json"
    assert cp.main(_args(world, **{"--out": str(out)})) == 0
    rep = json.loads(out.read_text())
    assert rep["passed"] and all(rep["checks"].values()) and rep["cosine_min"] > 0.9999
    assert rep["n"] == 120 and set(rep["quality_test"]) == {"f1", "recall_R2", "pr_auc"}   # default: all rows
    assert "check_parity: OK" in capsys.readouterr().out


def test_cli_missing_inputs_is_exit_2(world, tmp_path):
    assert cp.main(_args(world, **{"--head": str(tmp_path / "nope.joblib")})) == 2
    assert cp.main(_args(world, **{"--assets": str(tmp_path / "empty")})) == 2


def test_cli_detects_tampered_encoder_and_wrong_meta(world, tmp_path):
    import shutil
    d = tmp_path / "a"
    shutil.copytree(world / "assets", d)
    meta = json.loads((d / "encoder_meta.json").read_text())
    meta["revision"] = "1" * 40
    (d / "encoder_meta.json").write_text(json.dumps(meta))
    assert cp.main(_args(world, **{"--assets": str(d)})) == 1            # meta does not match the head
    (d / "encoder_meta.json").write_text(json.dumps({**meta, "revision": "0" * 40}))
    with open(d / "encoder.onnx", "ab") as f:
        f.write(b"x")
    assert cp.main(_args(world, **{"--assets": str(d)})) == 1            # sha256 mismatch


def test_cli_fails_when_quality_is_below_the_benchmark(world, tmp_path):
    bench = json.loads((world / "bench.json").read_text())
    bench["test"]["f1"] += 0.05
    (tmp_path / "b.json").write_text(json.dumps(bench))
    assert cp.main(_args(world, **{"--benchmark": str(tmp_path / "b.json")})) == 1
    assert cp.main(_args(world, **{"--benchmark": str(tmp_path / "none.json")})) == 2


def test_cli_detects_head_that_is_not_the_reported_model(world, tmp_path):
    import yaml
    p = yaml.safe_load((world / "params.yaml").read_text())
    (tmp_path / "m.json").write_text(json.dumps({"val": {"f1": 0.5}}))
    p["evaluate"]["metrics"] = str(tmp_path / "m.json")
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(p))
    assert cp.main(_args(world, **{"--params": str(tmp_path / "params.yaml")})) == 1
