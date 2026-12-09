"""Export the pinned query encoder to ONNX for serving (no torch at serving time). Owner: C.

    python scripts/export_onnx.py              # fp32 -> serving/assets/{encoder.onnx, tokenizer.json, encoder_meta.json}
    python scripts/export_onnx.py --int8       # weight-only int8 (smaller; what we ship; must pass check_parity)
    python scripts/export_onnx.py --fp16-weights                       # fp16 storage, fp32 compute (half size)
    python scripts/export_onnx.py --fp16-weights --from-onnx serving/assets/encoder.onnx   # convert, no torch

--fp16-weights is the lossless alternative to --int8 if the parity gate ever needs exact probabilities: large
weights are stored as fp16 and a Cast node turns each back into fp32 when the session loads, so every operator
still computes in fp32. For bge-small every weight is already an exact fp16 value (identical embeddings,
63.5 MB, under Vercel's 100 MB CLI upload limit).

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


def fp16_weights(src: Path, dst: Path, min_elems: int = 1024) -> int:
    """Store every fp32 initializer with >= min_elems values as fp16 + a Cast back to fp32 (half the file size,
    fp32 compute). Small tensors (biases, LayerNorm) stay fp32. Returns the number of tensors converted."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    used_in_subgraphs = any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                            for n in g.node for a in n.attribute)
    if used_in_subgraphs:
        raise ValueError("graph has subgraphs (If/Loop); fp16_weights only handles flat graphs")
    graph_inputs = {i.name for i in g.input}
    keep, casts = [], []
    for init in g.initializer:
        n = int(np.prod(init.dims)) if len(init.dims) else 1
        if init.data_type == TensorProto.FLOAT and n >= min_elems and init.name not in graph_inputs:
            half = numpy_helper.to_array(init).astype(np.float16)
            new = numpy_helper.from_array(half, init.name + "__fp16")
            keep.append(new)
            casts.append(helper.make_node("Cast", [new.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__to_fp32"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)          # casts first: graph stays topologically sorted
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return len(casts)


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
               dim: int, fp16: bool = False) -> dict:
    import importlib.metadata as md
    vers = {}
    for pkg in ("torch", "transformers", "onnx", "onnxruntime", "tokenizers"):
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = None
    return {"hf_id": cfg["hf_id"], "revision": str(cfg["revision"]), "query_prefix": cfg.get("query_prefix", ""),
            "max_seq_length": max_seq_length, "pooling": "cls", "normalize": True, "dim": dim, "int8": bool(int8),
            "weights": "int8" if int8 else ("fp16" if fp16 else "fp32"),
            "opset": opset, "size_mb": round(enc_path.stat().st_size / 2**20, 1),
            "sha256": {"encoder.onnx": sha256(enc_path), "tokenizer.json": sha256(tok_path)}, "versions": vers}


def convert_existing(src: Path, out: Path, cfg: dict, max_seq: int, min_cos: float) -> int:
    """--fp16-weights --from-onnx: convert an fp32 graph already exported by this script, without torch.
    Sanity check: embeddings of SAMPLE_TEXTS vs the fp32 graph. encoder_meta.json keeps the export's fields
    (model, revision, torch/transformers versions) and gets the new weights / size / sha256."""
    import importlib.metadata as md

    from serving.onnx_encoder import ENCODER_FILE, META_FILE, TOKENIZER_FILE, OnnxEncoder

    tok_path, enc_path, meta_path = out / TOKENIZER_FILE, out / ENCODER_FILE, out / META_FILE
    if not (tok_path.exists() and meta_path.exists()):
        print(f"export_onnx: {tok_path} and {meta_path} must exist (dvc pull serving/assets first)", file=sys.stderr)
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("weights", "int8" if meta.get("int8") else "fp32") != "fp32":
        print(f"export_onnx: {src} is not an fp32 export (meta weights={meta.get('weights')})", file=sys.stderr)
        return 2
    prefix = cfg.get("query_prefix", "")
    fp32_copy = out / "_fp32.onnx"
    shutil.copyfile(src, fp32_copy)                 # src may be enc_path itself
    try:
        ref = OnnxEncoder(fp32_copy, tok_path, max_seq, prefix).encode(SAMPLE_TEXTS)
        n = fp16_weights(fp32_copy, enc_path)
    finally:
        fp32_copy.unlink(missing_ok=True)
    got = OnnxEncoder(enc_path, tok_path, max_seq, prefix).encode(SAMPLE_TEXTS)
    cos = (ref * got).sum(axis=1)
    print(f"export_onnx: fp16 weights for {n} tensors; sanity cosine vs fp32 graph: min {cos.min():.6f}")
    if cos.min() < min_cos:
        print(f"export_onnx: FAILED sanity check (min cosine {cos.min():.6f} < {min_cos})", file=sys.stderr)
        return 1
    meta.update(weights="fp16", size_mb=round(enc_path.stat().st_size / 2**20, 1))
    meta["sha256"] = {"encoder.onnx": sha256(enc_path), "tokenizer.json": sha256(tok_path)}
    for pkg in ("onnx", "onnxruntime"):
        try:
            meta.setdefault("versions", {})[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"export_onnx: {enc_path} {meta['size_mb']} MB, meta -> {meta_path}")
    print("next: python scripts/check_parity.py ; dvc add serving/assets/encoder.onnx")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bge-small", help="key in params features.embedding_models")
    ap.add_argument("--out-dir", default="serving/assets")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--int8", action="store_true", help="weight-only int8 quantisation")
    ap.add_argument("--fp16-weights", action="store_true", help="fp16 weight storage, fp32 compute (half size)")
    ap.add_argument("--from-onnx", default=None,
                    help="with --fp16-weights: convert this existing fp32 ONNX instead of exporting (no torch); "
                         "the sanity check then compares with that fp32 graph")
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
    if a.int8 and a.fp16_weights:
        ap.error("choose one of --int8 and --fp16-weights")
    if a.from_onnx:
        if not a.fp16_weights:
            ap.error("--from-onnx is only for --fp16-weights")
        return convert_existing(Path(a.from_onnx), out, cfg, max_seq, a.min_cos)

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
    elif a.fp16_weights:
        print(f"export_onnx: fp16 weights for {fp16_weights(tmp, enc_path)} tensors")
        tmp.unlink()
    else:
        tmp.replace(enc_path)

    prefix = cfg.get("query_prefix", "")
    ref = torch_reference(model, tok_path, SAMPLE_TEXTS, max_seq, prefix)
    got = OnnxEncoder(enc_path, tok_path, max_seq, prefix).encode(SAMPLE_TEXTS)
    cos = (ref * got).sum(axis=1)
    kind = "int8" if a.int8 else ("fp16 weights" if a.fp16_weights else "fp32")
    print(f"export_onnx: sanity cosine vs torch: min {cos.min():.6f} ({kind})")
    if cos.min() < a.min_cos:
        print(f"export_onnx: FAILED sanity check (min cosine {cos.min():.6f} < {a.min_cos})", file=sys.stderr)
        return 1
    meta = build_meta(cfg, enc_path, tok_path, a.int8, a.opset, max_seq, int(got.shape[1]), fp16=a.fp16_weights)
    (out / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"export_onnx: {enc_path} {meta['size_mb']} MB, meta -> {out / META_FILE}")
    print("next: python scripts/check_parity.py ; dvc add serving/assets/encoder.onnx serving/assets/tokenizer.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
