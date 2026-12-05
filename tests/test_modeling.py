"""Unit tests for src/modeling.py: synthetic data and an injected loader, no embeddings, no MLflow."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.modeling import (FeatureStore, candidate_specs, fit_candidate, kb_selection, make_classifier,
                          predict_scores, select_champion, spec_name, spec_params)

CFG = yaml.safe_load("""
tfidf: {ngram_range: [[1, 2]], C: [1.0, 10.0], min_df: 1, max_features: 1000}
retrieval: {models: [m1, m2], kb: [kb, 3], feature_sets: [retr, retr+emb], top_k: 3, loo_mask: group}
classifiers:
  - {type: logreg, C: 0.1}
  - {type: logreg, C: 1.0}
  - {type: hgb, max_leaf_nodes: 15, max_iter: 20}
  - {type: hgb, max_leaf_nodes: 31, max_iter: 20}
class_weight: balanced
""")
INTENTS = ["a", "b", "c"]
WORDS = ["alpha", "beta", "gamma"]      # tf-idf ignores 1-char tokens


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _world(seed=0, n=60, dim=8):
    """3 intents with distinct centres; intent 'c' queries are the positives. Pool = train responses."""
    rng = np.random.default_rng(seed)
    centres = np.eye(dim)[:3] * 3

    def split(start, n_rows):
        intent = rng.integers(0, 3, n_rows)
        emb = _unit(centres[intent] + rng.normal(0, 0.5, (n_rows, dim)))
        df = pd.DataFrame({"row_id": np.arange(start, start + n_rows), "query": [f"q{i} about {WORDS[k]} please"
                           for i, k in zip(range(n_rows), intent)], "intent": [INTENTS[k] for k in intent],
                           "group_id": np.arange(start, start + n_rows) // 2,      # groups of 2 rows
                           "label_escalate": (intent == 2).astype(int),
                           "label_rule": np.where(intent == 2, "R1", "R0")})
        return df, emb

    (tr, e_tr), (va, e_va), (te, e_te) = split(0, n), split(1000, 30), split(2000, 30)
    pool = tr[["row_id", "intent"]].assign(kb_id=[f"kb{i}" for i in range(n)])
    data = {"train": e_tr, "val": e_va, "test": e_te, "pool": e_tr.copy(), "pool_table": pool}
    kb = pool.groupby("intent").head(5)[["row_id", "intent"]]
    return {"train": tr, "val": va, "test": te}, kb, data


def _store(loo="group", twin=False, **kw):
    splits, kb, data = _world(**kw)
    if twin:      # train rows 0 and 1 (same group) become near-identical, so each is the other's top-1
        for k in ("train", "pool"):
            data[k][1] = data[k][0]
    return FeatureStore(splits, kb, None, seed=1, top_k=3, loo_mask=loo, loader=lambda m: data)


def test_candidate_count_and_names_unique():
    specs = candidate_specs(CFG)
    assert len(specs) == 2 + 2 * 2 * 2 * 4
    assert len({spec_name(s) for s in specs}) == len(specs)
    assert specs[0]["kind"] == "tfidf" and specs[-1]["kind"] == "features"
    assert all(isinstance(v, (str, int, float)) for s in specs for v in spec_params(s).values())


def test_unknown_feature_set_rejected():
    with pytest.raises(ValueError):
        candidate_specs({**CFG, "retrieval": {**CFG["retrieval"], "feature_sets": ["nope"]}})


def test_kb_selection_kb_and_cap_deterministic():
    _, kb, data = _world()
    pool = data["pool_table"]
    k1 = kb_selection(pool, "kb", kb["row_id"], 1)
    assert set(pool.loc[k1, "row_id"]) == set(kb["row_id"])
    a, b = kb_selection(pool, 4, kb["row_id"], 1), kb_selection(pool, 4, kb["row_id"], 1)
    assert (a == b).all()
    assert (pool[a].groupby("intent").size() <= 4).all() and a.sum() == 12
    assert not (a == kb_selection(pool, 4, kb["row_id"], 2)).all()      # seed matters


def test_group_mask_hides_siblings_row_mask_does_not():
    g, r = _store("group", twin=True), _store("row", twin=True)
    top1_group = g.retrieval("m1", 10**6, "train")[0][:, 0]
    top1_row = r.retrieval("m1", 10**6, "train")[0][:, 0]
    assert top1_row[0] > 0.999 and top1_row[1] > 0.999          # row mask: the twin sibling leaks through
    assert top1_group[0] < 0.999 and top1_group[1] < 0.999      # group mask hides it
    assert (top1_group <= top1_row + 1e-6).all()
    # val/test are never masked: their features equal the unmasked computation
    from src.features import retrieval_features
    _, _, data = _world()
    X, _ = retrieval_features(data["val"], data["pool"], data["pool_table"]["intent"].to_numpy(),
                              data["pool_table"]["row_id"].to_numpy(), np.full(30, -1), k=3)
    assert np.allclose(_store("group").retrieval("m1", 10**6, "val")[0], X)


def test_matrix_shapes_and_feature_sets():
    s = _store()
    base = {"model": "m1", "kb": "kb"}
    Xr, nr = s.matrix({**base, "feature_set": "retr"}, "val")
    Xe, ne = s.matrix({**base, "feature_set": "retr+emb"}, "val")
    assert Xr.shape == (30, 5 + 3 + 2) and len(nr) == Xr.shape[1]       # 5 summary + 3 per-intent + 2 length
    assert Xe.shape == (30, Xr.shape[1] + 8) and ne[-1] == "emb_7"
    assert np.isfinite(Xe).all()
    assert s.kb_size("m1", "kb") == 15


def test_embedding_row_mismatch_is_an_error():
    splits, kb, data = _world()
    data["val"] = data["val"][:-1]
    s = FeatureStore(splits, kb, None, seed=1, loader=lambda m: data)
    with pytest.raises(SystemExit):
        s.matrix({"model": "m1", "kb": "kb", "feature_set": "retr"}, "val")


@pytest.mark.parametrize("clf", CFG["classifiers"])
def test_make_classifier_fits(clf):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(80, 5)), rng.integers(0, 2, 80)
    p = make_classifier(clf, "balanced", 1).fit(X, y).predict_proba(X)
    assert p.shape == (80, 2) and np.isfinite(p).all()
    with pytest.raises(ValueError):
        make_classifier({"type": "svm"}, None, 1)


def test_fit_candidate_text_and_features_learn_the_signal():
    s = _store()
    for spec in (candidate_specs(CFG)[0],
                 {"kind": "features", "model": "m1", "kb": "kb", "feature_set": "retr+emb",
                  "clf": {"type": "logreg", "C": 1.0}}):
        res = fit_candidate(spec, CFG, 1, s)
        assert res["val_metrics"]["f1"] > 0.8 and 0 <= res["champion"]["threshold"] <= 1
        p = predict_scores(res["champion"], "test", s)
        assert p.shape == (30,) and ((0 <= p) & (p <= 1)).all()


def test_select_champion_ties_prefer_earlier():
    r = [{"val_metrics": {"f1": 0.9, "pr_auc": 0.9}}, {"val_metrics": {"f1": 0.95, "pr_auc": 0.9}},
         {"val_metrics": {"f1": 0.95, "pr_auc": 0.9}}, {"val_metrics": {"f1": 0.95, "pr_auc": 0.8}}]
    assert select_champion(r) == 1