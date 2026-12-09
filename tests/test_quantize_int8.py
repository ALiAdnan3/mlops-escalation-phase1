"""Weight-only int8 (scripts/export_onnx.quantize_int8) on a small synthetic transformer-like ONNX graph."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V, D, H, L = 600, 64, 128, 3


def _export_module():
    spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "scripts" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _graph(path: Path):
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array((rng.normal(size=(V, D)) * 0.05).astype(np.float32), "wemb")]
    nodes = [helper.make_node("Gather", ["wemb", "ids"], ["x0"], name="emb")]
    for i in range(L):
        inits += [numpy_helper.from_array((rng.normal(size=(D, H)) * 0.05).astype(np.float32), f"w1_{i}"),
                  numpy_helper.from_array((rng.normal(size=(H, D)) * 0.05).astype(np.float32), f"w2_{i}")]
        nodes += [helper.make_node("MatMul", [f"x{i}", f"w1_{i}"], [f"h{i}"], name=f"m1_{i}"),
                  helper.make_node("Relu", [f"h{i}"], [f"r{i}"]),
                  helper.make_node("MatMul", [f"r{i}", f"w2_{i}"], [f"o{i}"], name=f"m2_{i}"),
                  helper.make_node("Add", [f"x{i}", f"o{i}"], [f"x{i + 1}"])]
    g = helper.make_graph(nodes, "t", [helper.make_tensor_value_info("ids", TensorProto.INT64, ["b", "s"])],
                          [helper.make_tensor_value_info(f"x{L}", TensorProto.FLOAT, ["b", "s", D])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(path))


def _run(path, ids):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"ids": ids})[0]


def test_weight_only_int8_is_smaller_and_close(tmp_path):
    src, dst = tmp_path / "f32.onnx", tmp_path / "i8.onnx"
    _graph(src)
    _export_module().quantize_int8(src, dst, min_numel=1000)
    assert os.path.getsize(dst) < 0.4 * os.path.getsize(src)
    ids = np.random.default_rng(1).integers(0, V, size=(5, 9)).astype(np.int64)
    a, b = _run(src, ids)[:, 0], _run(dst, ids)[:, 0]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    assert cos.min() > 0.995
    ops = {n.op_type for n in onnx.load(str(dst)).graph.node}
    assert {"DequantizeLinear", "Cast", "Mul"} <= ops
    assert not any(i.data_type == TensorProto.FLOAT and i.name in ("wemb", "w1_0") for i in onnx.load(str(dst)).graph.initializer)


def test_small_weights_are_left_alone(tmp_path):
    src, dst = tmp_path / "f32.onnx", tmp_path / "same.onnx"
    _graph(src)
    _export_module().quantize_int8(src, dst, min_numel=10**9)
    ids = np.arange(12, dtype=np.int64).reshape(2, 6)
    assert np.array_equal(_run(src, ids), _run(dst, ids))
