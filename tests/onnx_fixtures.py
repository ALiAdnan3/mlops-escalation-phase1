"""Tiny random BERT + WordPiece tokenizer + ONNX export, shared by the encoder and parity tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORDS = ("where is my order the a to i want talk human agent please cancel change shipping address how do "
         "complaint nobody answers emails refund payment account delete").split()
VOCAB = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + WORDS + list("abcdefghijklmnopqrstuvwxyz"))}
PREFIX = "Represent this sentence for searching relevant passages: "
TEXTS = ["where is my order", "I want to talk to a human agent please", "cancel order {{Order Number}}",
         "THIS IS A COMPLAINT!!! nobody answers my emails", "how do i change my shipping address",
         " ".join(["refund"] * 80), "x"]


def load_export_module():
    spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "scripts" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    tok = Tokenizer(models.WordPiece(VOCAB, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.save(str(path))


def tiny_model(seed: int = 0, hidden: int = 16):
    import torch
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=len(VOCAB), hidden_size=hidden, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    return BertModel(cfg, ).eval()


def build_assets(dirpath: Path, max_seq: int = 32, int8: bool = False):
    """Export the tiny model + tokenizer into dirpath like scripts/export_onnx.py does. Returns (model, meta)."""
    ex = load_export_module()
    dirpath.mkdir(parents=True, exist_ok=True)
    model = tiny_model()
    write_tokenizer(dirpath / "tokenizer.json")
    tmp = dirpath / "_fp32.onnx"
    ex.export_model(model, tmp)
    if int8:
        ex.quantize_int8(tmp, dirpath / "encoder.onnx")
        tmp.unlink()
    else:
        tmp.replace(dirpath / "encoder.onnx")
    cfg = {"hf_id": "tiny/bert", "revision": "0" * 40, "query_prefix": PREFIX}
    meta = ex.build_meta(cfg, dirpath / "encoder.onnx", dirpath / "tokenizer.json", int8, 17, max_seq,
                         int(model.config.hidden_size))
    import json
    (dirpath / "encoder_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta
