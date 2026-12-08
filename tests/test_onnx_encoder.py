"""ONNX export + OnnxEncoder against the torch model, on a tiny random BERT (no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).parent))     # onnx_fixtures.py sits next to this file

for _m in ("torch", "transformers", "onnx", "onnxscript", "onnxruntime", "tokenizers"):
    pytest.importorskip(_m)

import onnx_fixtures as fx  # noqa: E402
from serving.onnx_encoder import HashEncoder, OnnxEncoder, clean  # noqa: E402


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("assets")
    model, meta = fx.build_assets(d)
    return d, model, meta


def _ref(model, d, texts, prefix=fx.PREFIX):
    return fx.load_export_module().torch_reference(model, d / "tokenizer.json", texts, 32, prefix)


def test_matches_torch_reference(assets):
    d, model, _ = assets
    enc = OnnxEncoder.from_dir(d)
    got, ref = enc.encode(fx.TEXTS), _ref(model, d, fx.TEXTS)
    assert got.shape == (len(fx.TEXTS), 16) and got.dtype == np.float32
    assert ((got * ref).sum(axis=1) > 0.99999).all()
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)


def test_batching_does_not_change_vectors(assets):
    d, _, _ = assets
    full = OnnxEncoder.from_dir(d, batch_size=64).encode(fx.TEXTS)
    small = OnnxEncoder.from_dir(d, batch_size=2).encode(fx.TEXTS)
    one = np.vstack([OnnxEncoder.from_dir(d).encode([t]) for t in fx.TEXTS])
    assert np.allclose(full, small, atol=1e-5) and np.allclose(full, one, atol=1e-5)


def test_prefix_only_for_queries(assets):
    d, model, _ = assets
    enc = OnnxEncoder.from_dir(d)
    q, doc = enc.encode(["where is my order"]), enc.encode(["where is my order"], is_query=False)
    assert not np.allclose(q, doc)
    assert (doc * _ref(model, d, ["where is my order"], prefix="")).sum() > 0.99999


def test_placeholders_cleaned_and_empty_input(assets):
    d, _, _ = assets
    enc = OnnxEncoder.from_dir(d)
    assert clean("cancel {{Order Number}} now") == "cancel Order Number now"
    assert np.allclose(enc.encode(["cancel {{order}}"]), enc.encode(["cancel order"]))
    assert enc.encode([]).shape == (0, 16)


def test_int8_runs_and_is_close(tmp_path):
    model, _ = fx.build_assets(tmp_path, int8=True)
    got = OnnxEncoder.from_dir(tmp_path).encode(fx.TEXTS)
    ref = _ref(model, tmp_path, fx.TEXTS)
    assert np.isfinite(got).all() and ((got * ref).sum(axis=1) > 0.9).all()


def test_meta_has_hashes(assets):
    _, _, meta = assets
    assert set(meta["sha256"]) == {"encoder.onnx", "tokenizer.json"} and meta["pooling"] == "cls"


def test_hash_encoder_stub_interface():
    e = HashEncoder().encode(["a b", ""])
    assert e.shape == (2, 384) and np.allclose(np.linalg.norm(e, axis=1), 1)
