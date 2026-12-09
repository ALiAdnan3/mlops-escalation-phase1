"""Export the pinned query encoder to ONNX for serving (no torch at serving time). Owner: C.

    python scripts/export_onnx.py              # fp32 -> serving/assets/{encoder.onnx, tokenizer.json, encoder_meta.json}
    python scripts/export_onnx.py --int8       # weight-only int8 (smaller; what we ship; must pass check_parity)

Model, revision and query prefix come from params.yaml (features.embedding_models.<--model>, default bge-small);
the revision is the pinned commit. The graph returns last_hidden_state; CLS pooling and L2 normalisation
are done in numpy by serving/onnx_encoder.py. After export: `python scripts/check_parity.py`, then
`dvc add serving/assets/encoder.onnx serving/assets/tokenizer.json` and commit the .dvc files + encoder_meta.json.
Needs (export only): torch, transformers, onnx, onnxscript, onnxruntime, tokenizers, huggingface_hub.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_TEXTS = ["where is my order", "I want to talk to a human agent please", "cancel order {{Order Number}}",
                "THIS IS A COMPLAINT!!! nobody answers my emails", "how do i change my shipping address"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model(model, out_path: Path, opset: int = 17) -> None:
    """HF BertModel -> ONNX with dynamic batch and sequence axes; output = last_hidden_state."""
    import torch
    from torch.export import Dim

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state

    wrap = Wrap(model).eval()
    ids = torch.randint(5, 100, (2, 16))
    mask, tt = torch.ones(2, 16, dtype=torch.long), torch.zeros(2, 16, dtype=torch.long)
    batch = Dim("batch", min=1, max=256)
    seq = Dim("seq", min=2, max=int(model.config.max_position_embeddings))
    shapes = {k: {0: batch, 1: seq} for k in ("input_ids", "attention_mask", "token_type_ids")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(wrap, (ids, mask, tt), str(out_path),
                          input_names=["input_ids", "attention_mask", "token_type_ids"],
                          output_names=["last_hidden_state"], dynamic_shapes=shapes,
                          opset_version=opset, dynamo=True, external_data=False)


def quantize_int8(src: Path, dst: Path, min_numel: int = 4096) -> None:
    """Weight-only int8: every large fp32 2-D weight becomes int8 + one scale per output channel.

    MatMul B (K, N)   -> int8 + DequantizeLinear(axis=1); ORT folds it to fp32 when the session loads.
    Gather table (V, D) -> int8 rows; only the gathered rows are dequantised (Gather, Cast, Mul).
    Activations stay fp32. (onnxruntime's dynamic quantisation also quantises activations and gave a min
    cosine of 0.962 against torch on bge-small; this keeps the error to the weight rounding.)
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    uses: dict[str, list[tuple[str, int]]] = {}
    for n in g.node:
        for i, name in enumerate(n.input):
            uses.setdefault(name, []).append((n.op_type, i))

    def quant(arr: np.ndarray, axis: int):
        """symmetric int8, one scale per index of `axis`."""
        other = 1 - axis
        absmax = np.abs(arr).max(axis=other)
        scale = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float32)
        shape = [1, 1]
        shape[axis] = -1
        q = np.clip(np.round(arr / scale.reshape(shape)), -127, 127).astype(np.int8)
        return q, scale

    keep, new_init, gather_of, dq_nodes = [], [], {}, []
    for init in g.initializer:
        u = uses.get(init.name, [])
        arr = numpy_helper.to_array(init) if init.data_type == TensorProto.FLOAT else None
        if arr is None or arr.ndim != 2 or arr.size < min_numel or not u:
            keep.append(init)
            continue
        if all(op == "Gather" and i == 0 for op, i in u):
            q, scale = quant(arr, 0)
            gather_of[init.name] = (init.name + "_q8", init.name + "_scale")
        elif all(op == "MatMul" and i == 1 for op, i in u):
            q, scale = quant(arr, 1)
            dq_nodes.append(helper.make_node("DequantizeLinear", [init.name + "_q8", init.name + "_scale"],
                                             [init.name], axis=1, name=init.name + "_dq"))
        else:
            keep.append(init)
            continue
        new_init += [numpy_helper.from_array(q, init.name + "_q8"), numpy_helper.from_array(scale, init.name + "_scale")]

    nodes = []
    for n in g.node:
        if n.op_type == "Gather" and n.input[0] in gather_of:
            q8, sc = gather_of[n.input[0]]
            tag = n.name or n.output[0]
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            nodes += [
                helper.make_node("Gather", [q8, n.input[1]], [tag + "_rows8"], axis=axis, name=tag + "_g8"),
                helper.make_node("Cast", [tag + "_rows8"], [tag + "_rowsf"], to=TensorProto.FLOAT, name=tag + "_cast"),
                helper.make_node("Gather", [sc, n.input[1]], [tag + "_s"], axis=0, name=tag + "_gs"),
                helper.make_node("Unsqueeze", [tag + "_s", tag + "_ax"], [tag + "_su"], name=tag + "_unsq"),
                helper.make_node("Mul", [tag + "_rowsf", tag + "_su"], list(n.output), name=tag + "_mul"),
            ]
            new_init.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), tag + "_ax"))
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(dq_nodes + nodes)
    del g.initializer[:]
    g.initializer.extend(keep + new_init)
    if not any(o.domain in ("", "ai.onnx") and o.version >= 13 for o in m.opset_import):
        raise SystemExit("quantize_int8: needs opset >= 13")
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def torch_reference(model, tokenizer_path: Path, texts: list[str], max_seq_length: int, prefix: str) -> np.ndarray:
    """CLS + L2 embeddings from the torch model with the same tokenizer file (export sanity check)."""
    import torch
    from tokenizers import Tokenizer

    from serving.onnx_encoder import clean
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=max_seq_length)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    enc = tok.encode_batch([prefix + clean(t) for t in texts])
    ids = torch.tensor([e.ids for e in enc])
    mask = torch.tensor([e.attention_mask for e in enc])
    with torch.no_grad():
        h = model(input_ids=ids, attention_mask=mask, token_type_ids=torch.zeros_like(ids)).last_hidden_state
    cls = h[:, 0, :].numpy().astype(np.float32)
    return cls / np.linalg.norm(cls, axis=1, keepdims=True)


def build_meta(cfg: dict, enc_path: Path, tok_path: Path, int8: bool, opset: int, max_seq_length: int,
               dim: int) -> dict:
    import importlib.metadata as md
    vers = {}
    for pkg in ("torch", "transformers", "onnx", "onnxruntime", "tokenizers"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    return {"hf_id": cfg["hf_id"], "revision": str(cfg["revision"]), "query_prefix": cfg.get("query_prefix", ""),
            "max_seq_length": max_seq_length, "pooling": "cls", "normalize": True, "dim": dim, "int8": bool(int8),
            "opset": opset, "size_mb": round(enc_path.stat().st_size / 2**20, 1),
            "sha256": {"encoder.onnx": sha256(enc_path), "tokenizer.json": sha256(tok_path)}, "versions": vers}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bge-small", help="key in params features.embedding_models")
    ap.add_argument("--out-dir", default="serving/assets")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--int8", action="store_true", help="weight-only int8 quantisation")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--min-cos", type=float, default=0.999, help="export sanity check vs torch")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))

    import yaml
    params = yaml.safe_load(open(a.params, encoding="utf-8"))
    cfg = params["features"]["embedding_models"][a.model]
    max_seq = int(params["features"]["max_seq_length"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import transformers
    from huggingface_hub import hf_hub_download
    from serving.onnx_encoder import ENCODER_FILE, META_FILE, TOKENIZER_FILE, OnnxEncoder

    print(f"export_onnx: {cfg['hf_id']} @ {cfg['revision']}")
    model = transformers.AutoModel.from_pretrained(cfg["hf_id"], revision=str(cfg["revision"]),
                                                   attn_implementation="eager").eval()
    tok_path = out / TOKENIZER_FILE
    shutil.copyfile(hf_hub_download(cfg["hf_id"], "tokenizer.json", revision=str(cfg["revision"])), tok_path)
    enc_path = out / ENCODER_FILE
    tmp = out / "_fp32.onnx"
    export_model(model, tmp, a.opset)
    if a.int8:
        quantize_int8(tmp, enc_path)
        tmp.unlink()
    else:
        tmp.replace(enc_path)

    prefix = cfg.get("query_prefix", "")
    ref = torch_reference(model, tok_path, SAMPLE_TEXTS, max_seq, prefix)
    got = OnnxEncoder(enc_path, tok_path, max_seq, prefix).encode(SAMPLE_TEXTS)
    cos = (ref * got).sum(axis=1)
    print(f"export_onnx: sanity cosine vs torch: min {cos.min():.6f} ({'int8' if a.int8 else 'fp32'})")
    if cos.min() < a.min_cos:
        print(f"export_onnx: FAILED sanity check (min cosine {cos.min():.6f} < {a.min_cos})", file=sys.stderr)
        return 1
    meta = build_meta(cfg, enc_path, tok_path, a.int8, a.opset, max_seq, int(got.shape[1]))
    (out / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"export_onnx: {enc_path} {meta['size_mb']} MB, meta -> {out / META_FILE}")
    print("next: python scripts/check_parity.py ; dvc add serving/assets/encoder.onnx serving/assets/tokenizer.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
