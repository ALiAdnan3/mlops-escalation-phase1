"""RetrievalEscalationModel serving API (top_matches, score_batch), pickling, build_deployable."""
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.model import RetrievalEscalationModel, build_deployable

ROOT = Path(__file__).resolve().parents[1]
INTENTS = ["complaint", "track_order", "payment_issue"]


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _model(with_text=True, seed=0):
    rng = np.random.default_rng(seed)
    kb = _unit(rng, 12)
    intents = np.array(INTENTS * 4)
    m = RetrievalEscalationModel(None, 0.5, kb, intents, {"hf_id": "x"}, "retr+emb", 3,
                                 kb_ids=[f"kb{i}" for i in range(12)] if with_text else None,
                                 kb_texts=[f"answer {i}" for i in range(12)] if with_text else None)
    qs = [f"query number {i}" for i in range(60)]
    emb = _unit(rng, 60)
    X = m.features(qs, emb)
    y = (X[:, 0] > np.median(X[:, 0])).astype(int)          # top-1 cosine decides
    m.classifier = LogisticRegression(max_iter=500).fit(X, y)
    return m, qs, emb


def test_top_matches_sorted_and_correct():
    m, qs, emb = _model()
    top = m.top_matches(emb[:5], n=3)
    sims = emb[:5] @ m.kb_emb.T
    for i, row in enumerate(top):
        assert [r["kb_id"] for r in row] == [f"kb{j}" for j in np.argsort(-sims[i])[:3]]
        assert [r["score"] for r in row] == sorted((r["score"] for r in row), reverse=True)
        assert set(row[0]) == {"kb_id", "intent", "text", "score"} and row[0]["text"].startswith("answer ")


def test_score_batch_matches_predict_proba_and_decision():
    m, qs, emb = _model()
    out = m.score_batch(qs, emb)
    p = m.predict_proba(qs, emb)[:, 1]
    assert len(out) == 60
    for o, pi in zip(out, p):
        assert abs(o["probability"] - pi) < 5e-5 and o["escalate"] == bool(pi >= m.threshold)
        assert o["intent"] == o["matches"][0]["intent"] and o["intent_confidence"] == o["matches"][0]["score"]
        assert set(o) == {"escalate", "probability", "threshold", "intent", "intent_confidence", "matches"}
    assert any(o["escalate"] for o in out) and not all(o["escalate"] for o in out)


def test_single_embedding_1d_is_accepted():
    m, qs, emb = _model()
    assert len(m.score_batch(qs[:1], emb[0])) == 1


def test_head_without_kb_text_raises_clear_error():
    m, qs, emb = _model(with_text=False)
    m.predict_proba(qs, emb)                                  # old behaviour still works
    with pytest.raises(ValueError, match="re-register"):
        m.top_matches(emb)


def test_pre_p2_pickle_without_attributes_still_loads_and_predicts(tmp_path):
    m, qs, emb = _model()
    del m.kb_ids, m.kb_texts                                  # what a v4 pickle looks like
    joblib.dump(m, tmp_path / "h.joblib")
    old = joblib.load(tmp_path / "h.joblib")
    assert old.predict_proba(qs, emb).shape == (60, 2)
    with pytest.raises(ValueError):
        old.top_matches(emb)


def test_pickle_roundtrip_keeps_everything(tmp_path):
    m, qs, emb = _model()
    joblib.dump(m, tmp_path / "h.joblib")
    m2 = joblib.load(tmp_path / "h.joblib")
    assert m2.score_batch(qs, emb) == m.score_batch(qs, emb) and list(m2.kb_ids) == list(m.kb_ids)


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        RetrievalEscalationModel(None, 0.5, np.zeros((3, 4)), ["a", "b", "c"], {}, "retr", 3, kb_ids=["x"])


def test_serving_imports_need_numpy_only():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import src.model, src.retrieval; "
            "bad = [m for m in ('pandas', 'yaml', 'torch', 'sklearn') if m in sys.modules]; "
            "sys.exit('imported: ' + ','.join(bad) if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout


class _Store:
    seed = 42

    def __init__(self, texts_kb):
        rng = np.random.default_rng(1)
        self.pool = pd.DataFrame({"kb_id": [f"p{i}" for i in range(10)], "intent": INTENTS * 3 + ["complaint"],
                                  "row_id": list(range(100, 110))})
        self.emb = _unit(rng, 10)
        self.kb = pd.DataFrame({"kb_id": ["k0", "k1", "k2"], "intent": INTENTS, "row_id": [101, 104, 105],
                                "text": texts_kb})

    def _load(self, model):
        return {"pool_table": self.pool, "pool": self.emb}


def _champ():
    return {"spec": {"kind": "features", "model": "bge-small", "kb": "kb", "feature_set": "retr"},
            "estimator": None, "threshold": 0.4}


def test_build_deployable_carries_aligned_ids_and_texts():
    texts = {100 + i: f"T{i}" for i in range(10)}
    store = _Store(["T1", "T4", " T5 "])
    m = build_deployable(_champ(), store, {"hf_id": "x"}, 3, texts=texts)
    assert list(m.kb_ids) == ["p1", "p4", "p5"] and m.kb_texts == ["T1", "T4", "T5"]
    assert m.kb_emb.shape == (3, 8) and np.allclose(m.kb_emb, store.emb[[1, 4, 5]])


def test_build_deployable_rejects_text_from_wrong_source():
    texts = {100 + i: f"T{i}" for i in range(10)}
    with pytest.raises(SystemExit, match="differ from kb.parquet"):
        build_deployable(_champ(), _Store(["T1", "OTHER", "T5"]), {}, 3, texts=texts)
    with pytest.raises(SystemExit, match="no text"):
        build_deployable(_champ(), _Store(["T1", "T4", "T5"]), {}, 3, texts={100: "x"})


def test_build_deployable_without_texts_still_works():
    m = build_deployable(_champ(), _Store(["a", "b", "c"]), {}, 3)
    assert m.kb_texts is None and list(m.kb_ids) == ["p1", "p4", "p5"]
