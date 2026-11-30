"""Features + EscalationModel, with a fake encoder so tests need no model download."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.training.features import Embedder, EmbeddingSpec, build_features, rank_kb, scalar_features, similarity
from src.training.model import EscalationModel

SPEC = EmbeddingSpec("fake/model", "0" * 40)


class FakeST:
    """Bag-of-words hashed into 32 dims, normalised. Counts calls so cache hits are visible."""
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **_):
        self.calls += 1
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, sum(map(ord, w)) % 32] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def save(self, path):
        pass


def fake_embedder(tmp_path=None):
    e = Embedder(SPEC, cache_dir=tmp_path)
    e._model = FakeST()
    return e


def test_scalar_features_by_hand():
    scores = np.array([[0.9, 0.5, 0.7, 0.1]])
    order = rank_kb(scores)                                     # [0, 2, 1, 3]
    intents = np.array(["a", "b", "a", "c"])
    f = scalar_features(scores, order, intents, ["two words"], top_k=3)[0]
    assert f == pytest.approx([0.9, 0.2, 0.7, 2 / 3, 2.0])


def test_rank_ties_go_to_lower_index():
    assert rank_kb(np.array([[0.5, 0.5, 0.9]])).tolist() == [[2, 0, 1]]


def test_feature_matrix_shape():
    emb = fake_embedder()
    q = emb.encode(["refund please", "talk to a human"], is_query=True)
    kb = emb.encode(["refund policy", "agent available", "track order"], is_query=False)
    s = similarity(q, kb)
    X = build_features(q, s, rank_kb(s), np.array(["r", "h", "t"]), ["refund please", "talk to a human"], top_k=2)
    assert X.shape == (2, 5 + 32)


def test_cache_returns_same_array_without_re_encoding(tmp_path):
    emb = fake_embedder(tmp_path)
    a = emb.encode(["cancel my order"], is_query=True)
    b = emb.encode(["cancel my order"], is_query=True)
    assert emb.model.calls == 1 and np.array_equal(a, b)


def test_query_prefix_only_on_queries(tmp_path):
    emb = Embedder(EmbeddingSpec("fake/model", "0" * 40, query_prefix="query: "), cache_dir=tmp_path)
    emb._model = FakeST()
    assert not np.array_equal(emb.encode(["refund"], is_query=True), emb.encode(["refund"], is_query=False))


@pytest.fixture
def tiny_model():
    emb = fake_embedder()
    kb = pd.DataFrame({"kb_id": [0, 1, 2], "intent": ["get_refund", "contact_human_agent", "track_order"],
                       "text": ["you can get a refund", "an agent will help", "track your order here"]})
    kb_emb = emb.encode(kb["text"].tolist(), is_query=False)
    queries = ["i want a refund", "let me talk to a human agent", "where is my order", "human please now"]
    y = np.array([0, 1, 0, 1])
    s = similarity(emb.encode(queries, is_query=True), kb_emb)
    X = build_features(emb.encode(queries, is_query=True), s, rank_kb(s), kb["intent"].to_numpy(), queries, 2)
    clf = LogisticRegression().fit(X, y)
    return EscalationModel(emb, kb, kb_emb, clf, threshold=0.5, top_k=2, meta={"model_version": "test"})


def test_predict_shape(tiny_model):
    out = tiny_model.predict(["refund my money", "human agent now"], n_matches=2)
    assert len(out) == 2 and len(out[0]["top_matches"]) == 2
    assert out[0]["escalate"] == (out[0]["probability"] >= 0.5)
    assert set(out[0]["features"]) == {"top1", "gap12", "mean_topk", "topk_intent_agreement", "query_len"}


def test_explain_one_entry_per_word(tiny_model):
    words = tiny_model.explain("please let me talk to a human")
    assert [w["word"] for w in words] == "please let me talk to a human".split()


def test_save_load_round_trip(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "m", save_embedder=False)
    loaded = EscalationModel.load(tmp_path / "m")
    loaded.embedder._model = FakeST()               # no saved embedder dir -> swap in the fake
    q = ["i want a refund", "human please"]
    assert np.allclose(loaded.score(q)["prob"], tiny_model.score(q)["prob"])
    assert loaded.threshold == 0.5 and loaded.meta["model_version"] == "test"
