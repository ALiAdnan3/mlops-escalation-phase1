"""src.retrieval (numpy only, used by serving) == src.features (training path)."""
import numpy as np

from src import features as train
from src import retrieval as serve


def _unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_retrieval_features_identical_including_leave_one_out():
    rng = np.random.default_rng(0)
    q, kb = _unit(rng, 50), _unit(rng, 40)
    intents = np.array(["a", "b", "c", "d"])[rng.integers(0, 4, 40)]
    kb_ids = np.arange(40)
    for q_ids in (np.full(50, -1), rng.integers(0, 60, 50)):
        for k in (1, 5, 50):
            a, na = train.retrieval_features(q, kb, intents, kb_ids, q_ids, k=k)
            b, nb = serve.retrieval_features(q, kb, intents, kb_ids, q_ids, k=k)
            assert na == nb and np.array_equal(a, b)


def test_length_features_identical():
    qs = ["", "  a  b ", "hello world", "été 😀 ok", "x" * 500, "tab\tseparated\nlines"]
    a, na = train.length_features(qs)
    b, nb = serve.length_features(qs)
    assert na == nb and a.dtype == b.dtype and np.array_equal(a, b)
    assert serve.length_features([])[0].shape == (0, 2)
