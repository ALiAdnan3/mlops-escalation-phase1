"""CPU vs GPU embedding speed (and how different the vectors are) for the pinned bge-small model.

    python scripts/benchmark_embeddings.py                 # CPU, the default venv
    .venv-gpu/Scripts/python scripts/benchmark_embeddings.py --device cuda   # GPU venv (CUDA torch)

Each run saves its vectors to .cache/bench/<device>.npy; when both exist the GPU run also reports the
largest difference from CPU, which is why CPU stays the default for the committed results (D56).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    os.environ["EMBED_DEVICE"] = args.device

    from src.training.features import Embedder, EmbeddingSpec
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    spec = EmbeddingSpec(**params["features"]["embedders"]["bge-small"])
    texts = pd.read_parquet("data/processed/val.parquet")["query"].head(args.n).tolist()

    emb = Embedder(spec, cache_dir=None, batch_size=params["features"]["batch_size"])
    emb.encode(texts[:64], is_query=True)                     # warm-up: weights, CUDA context
    start = time.perf_counter()
    vectors = emb.encode(texts, is_query=True)
    seconds = time.perf_counter() - start

    out = Path(".cache/bench")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{args.device}.npy", vectors)
    result = {"device": emb.device, "texts": len(texts), "seconds": round(seconds, 2),
              "texts_per_s": round(len(texts) / seconds, 1)}
    other = out / ("cpu.npy" if args.device == "cuda" else "cuda.npy")
    if other.exists():
        result["max_abs_diff_vs_other"] = float(np.abs(np.load(other) - vectors).max())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
