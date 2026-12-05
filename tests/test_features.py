"""Unit tests for Member C's retrieval features (synthetic embeddings, no models needed)."""
import numpy as np

from src.features import clean, length_features, retrieval_features


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# 6 KB entries, 2 intents (a, b), 3 entries each; orthogonal-ish clusters
KB = _unit([[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0, 1, 0], [0.1, 0.9, 0], [0.2, 0.8, 0]])
KB_INT = np.array(["a", "a", "a", "b", "b", "b"])
KB_ROW = np.array([10, 11, 12, 20, 21, 22])


def test_shapes_names_and_per_intent_columns():
    q = _unit([[1, 0, 0], [0, 1, 0]])
    X, names = retrieval_features(q, KB, KB_INT, KB_ROW, np.array([1, 2]), k=3)
    assert X.shape == (2, 5 + 2) and X.dtype == np.float32 and np.isfinite(X).all()
    assert names == ["top1", "gap12", "mean_topk", "agree_topk", "distinct_topk", "max_sim_a", "max_sim_b"]


def test_clear_query_has_high_top1_and_full_agreement():
    X, names = retrieval_features(_unit([[1, 0, 0]]), KB, KB_INT, KB_ROW, np.array([1]), k=3)
    f = dict(zip(names, X[0]))
    assert f["top1"] > 0.99 and f["agree_topk"] == 1.0 and f["max_sim_a"] > f["max_sim_b"]


def test_mixed_query_has_lower_agreement_than_clear_query():
    clear, _ = retrieval_features(_unit([[1, 0, 0]]), KB, KB_INT, KB_ROW, np.array([1]), k=3)
    mixed, names = retrieval_features(_unit([[1, 1, 0]]), KB, KB_INT, KB_ROW, np.array([1]), k=3)
    assert mixed[0, names.index("agree_topk")] < clear[0, names.index("agree_topk")]
    assert mixed[0, names.index("distinct_topk")] > clear[0, names.index("distinct_topk")]


def test_leave_one_out_masks_the_queries_own_kb_entry():
    q = KB[:1]                                              # identical to KB entry with row_id 10
    with_self, names = retrieval_features(q, KB, KB_INT, KB_ROW, np.array([999]), k=3)   # no mask hit
    masked, _ = retrieval_features(q, KB, KB_INT, KB_ROW, np.array([10]), k=3)           # own row masked
    assert with_self[0, 0] > 0.999 and masked[0, 0] < 0.999
    assert masked[0, 0] == KB[1] @ q[0] or abs(masked[0, 0] - float(KB[1] @ q[0])) < 1e-5


def test_fully_masked_intent_is_finite_not_minus_inf():
    kb, intents, rows = KB[:2], np.array(["a", "b"]), np.array([1, 2])
    X, _ = retrieval_features(kb[:1], kb, intents, rows, np.array([1]), k=2)   # intent a fully masked
    assert np.isfinite(X).all()


def test_chunking_does_not_change_results():
    q = _unit(np.random.default_rng(0).normal(size=(37, 3)))
    ids = np.arange(37)
    a, _ = retrieval_features(q, KB, KB_INT, KB_ROW, ids, k=3, chunk=4)
    b, _ = retrieval_features(q, KB, KB_INT, KB_ROW, ids, k=3, chunk=2048)
    assert np.allclose(a, b)


def test_clean_keeps_words_and_drops_braces():
    assert clean("check {{Order Number}} status") == "check Order Number status"


def test_length_features():
    X, names = length_features(["a b c", "hello"])
    assert names == ["qlen_tokens", "qlen_chars"] and X.tolist() == [[3.0, 5.0], [1.0, 5.0]]