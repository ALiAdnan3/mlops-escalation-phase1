"""evaluate helpers + the servable retrieval model (serving path must equal the training path)."""
import pickle

import numpy as np

from src.evaluate import comparison_table, plots, to_markdown
from src.model import EscalationModel, build_deployable
from src.modeling import fit_candidate, predict_scores
from tests.test_modeling import CFG, _store

EMBED = {"hf_id": "x", "revision": "0" * 40, "query_prefix": "", "max_seq_length": 32}


def _champion(spec):
    return fit_candidate(spec, CFG, 1, _store())["champion"]


def test_serving_path_equals_training_path():
    store = _store()
    for fs in ("retr", "retr+emb"):
        spec = {"kind": "features", "model": "m1", "kb": "kb", "feature_set": fs,
                "clf": {"type": "logreg", "C": 1.0}}
        champ = fit_candidate(spec, CFG, 1, store)["champion"]
        model = build_deployable(champ, store, EMBED, 3)
        val_emb = store._load("m1")["val"]
        p = model.predict_proba(store.splits["val"][["query"]], emb=val_emb)[:, 1]
        assert np.allclose(p, predict_scores(champ, "val", store), atol=1e-6)


def test_deployable_pickles_without_encoder_and_text_champion_is_plain():
    store = _store()
    spec = {"kind": "features", "model": "m1", "kb": "kb", "feature_set": "retr",
            "clf": {"type": "logreg", "C": 1.0}}
    model = build_deployable(_champion(spec), store, EMBED, 3)
    model._encoder = object()                       # would not pickle
    clone = pickle.loads(pickle.dumps(model))
    assert clone._encoder is None and clone.threshold == model.threshold
    text = build_deployable(_champion({"kind": "tfidf", "ngram_range": [1, 2], "C": 1.0}), store, EMBED, 3)
    assert isinstance(text, EscalationModel)
    assert set(text.predict(["q about gamma please", "q about alpha please"])) <= {0, 1}


def test_comparison_table_and_markdown():
    rows = {"a": {"val": {"f1": 0.5, "precision": 0.4}, "test": {"f1": 0.6}}, "b": {"test": {"f1": 0.9}}}
    t = comparison_table(rows)
    assert list(t["model"]) == ["a", "a", "b"] and t.loc[2, "f1"] == 0.9
    md = to_markdown(t)
    assert md.count("\n") == 5 and "0.900" in md


def test_plots_written(tmp_path):
    y = np.array([0, 0, 1, 1, 1, 0])
    files = plots(y, np.array([0.1, 0.4, 0.8, 0.6, 0.3, 0.2]), 0.5, tmp_path)
    assert all(f.exists() and f.stat().st_size > 1000 for f in files)