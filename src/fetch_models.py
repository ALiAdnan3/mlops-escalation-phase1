"""Download the pinned embedding models into the Hugging Face cache (Member C).

Run at Docker build time (`python -m src.fetch_models`) so the image already holds the exact model
revisions from params.yaml `features.embedding_models`, and `dvc repro` does not download them later.
Also useful locally to pre-warm the cache.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("USE_TF", "0")      # keep transformers off TensorFlow if it is installed
os.environ.setdefault("USE_FLAX", "0")

import yaml


def main(params_path: str = "params.yaml") -> int:
    from sentence_transformers import SentenceTransformer

    with open(params_path, encoding="utf-8") as f:
        feats = yaml.safe_load(f).get("features") or {}
    models = feats.get("embedding_models") or {}
    if not models:
        print(f"fetch_models: no features.embedding_models in {params_path}", file=sys.stderr)
        return 1

    for name, m in models.items():
        hf_id, revision = m["hf_id"], str(m["revision"])
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            print(f"fetch_models: {name}: `revision` must be a 40-character commit sha, in quotes, "
                  f"in params.yaml (got {revision!r})", file=sys.stderr)
            return 1
        print(f"fetch_models: {name}: {hf_id} @ {revision[:10]}")
        model = SentenceTransformer(hf_id, revision=revision, device="cpu")
        dim = model.encode([m.get("query_prefix", "") + "smoke test"], normalize_embeddings=True).shape[1]
        print(f"fetch_models: {name}: ok, embedding dim {dim}")
    return 0


if __name__ == "__main__":
    sys.exit(main())