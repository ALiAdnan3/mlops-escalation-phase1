"""Stage `features` (Member C): sentence embeddings + retrieval features for the escalation model.

What the stage does (heavy part, cached by DVC):
  1. builds the KB *pool*: every train-row response of an in-KB intent (R3 intents excluded, duplicate
     responses removed, via B's `src.kb.build_kb` with an unlimited cap). `kb_pool: kb` uses only
     data/processed/kb.parquet instead. The pool is a superset of kb.parquet, so `train` can sweep
     `kb_per_intent` without embedding anything again.
  2. for every model in params `features.embedding_models`: embeds all train/val/test queries
     (with the model's `query_prefix`) and all pool texts, L2-normalised, so a dot product = cosine.
  3. scores retrieval of each model on val/test against B's kb.parquet with src/metrics.py (in-KB
     queries only), so it compares directly with the BM25 baseline. -> reports/retrieval_metrics.json

What `train` imports (cheap part, computed per config):
  load_features()       cached embeddings + the pool table
  retrieval_features()  top-1 cosine, top-1/top-2 gap, mean top-k, top-k intent agreement, distinct
                        intents in top-k, and the best cosine to each KB intent (24 columns)
  length_features()     query length in tokens and characters

Leakage rules: the KB only ever contains TRAIN responses. A train query's own response may be in the
KB, so retrieval_features() masks every KB entry whose row_id equals the query's row_id
(leave-one-out); for val/test queries the mask never matches. Models are pretrained and fixed
(pinned revisions), so nothing is fitted on val/test.

    python -m src.features            # full stage (what `dvc repro` runs)
    python -m src.features --smoke    # 200 queries per split, tiny pool, temp dir, nothing tracked
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("USE_TF", "0")      # keep transformers off TensorFlow if it is installed
os.environ.setdefault("USE_FLAX", "0")

import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.kb import build_kb
from src.labels import load_label_config, out_of_kb_intents
from src.metrics import first_hit_ranks, retrieval_metrics

SPLITS = ("train", "val", "test")
_PLACEHOLDER = re.compile(r"\{\{([^}]*)\}\}")


# ------------------------------------------------------------------ text + embedding
def clean(text: str) -> str:
    """'{{Order Number}}' -> 'Order Number': keep the words, drop the template braces."""
    return _PLACEHOLDER.sub(r"\1", str(text)).strip()


def encode(model, texts, prefix: str, batch_size: int) -> np.ndarray:
    out = model.encode([prefix + clean(t) for t in texts], batch_size=batch_size,
                       normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    return np.asarray(out, dtype=np.float32)


def check_revision(name: str, revision) -> str:
    revision = str(revision)
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise SystemExit(f"features: {name}: `revision` must be a 40-character commit sha, in quotes, "
                         f"in params.yaml (got {revision!r})")
    return revision


# ------------------------------------------------------------------ retrieval features (used by train)
def retrieval_features(q_emb, kb_emb, kb_intents, kb_row_ids, q_row_ids, k: int = 5,
                       chunk: int = 2048) -> tuple[np.ndarray, list[str]]:
    """Per-query retrieval features against a KB. Embeddings must be L2-normalised.

    Columns: top1, gap12, mean_topk, agree_topk, distinct_topk, then max_sim_<intent> for each KB
    intent (sorted). A KB entry whose row_id equals the query's row_id is ignored (leave-one-out).
    """
    kb_intents, kb_row_ids = np.asarray(kb_intents), np.asarray(kb_row_ids)
    q_row_ids = np.asarray(q_row_ids)
    k = max(1, min(k, len(kb_intents)))
    order = np.argsort(kb_intents, kind="stable")
    uniq, starts = np.unique(kb_intents[order], return_index=True)
    kb_t = np.ascontiguousarray(kb_emb.T)
    blocks = []
    for s in range(0, len(q_emb), chunk):
        sims = q_emb[s:s + chunk] @ kb_t
        sims[q_row_ids[s:s + chunk, None] == kb_row_ids[None, :]] = -np.inf     # leave-one-out
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, 1)
        srt = np.argsort(-top_sims, axis=1, kind="stable")
        top, top_sims = np.take_along_axis(top, srt, 1), np.take_along_axis(top_sims, srt, 1)
        top_int = kb_intents[top]
        gap = top_sims[:, 0] - top_sims[:, 1] if k > 1 else np.zeros(len(top_sims), dtype=np.float32)
        distinct = np.array([len(set(row)) for row in top_int]) / k
        per_intent = np.maximum.reduceat(sims[:, order], starts, axis=1)
        block = np.column_stack([top_sims[:, 0], gap, top_sims.mean(axis=1),
                                 (top_int == top_int[:, :1]).mean(axis=1), distinct, per_intent])
        blocks.append(np.where(np.isfinite(block), block, 0.0).astype(np.float32))
    names = ["top1", "gap12", "mean_topk", "agree_topk", "distinct_topk"] + [f"max_sim_{i}" for i in uniq]
    return np.vstack(blocks), names


def length_features(queries) -> tuple[np.ndarray, list[str]]:
    q = pd.Series(list(queries), dtype=str)
    return (np.column_stack([q.str.split().str.len(), q.str.len()]).astype(np.float32),
            ["qlen_tokens", "qlen_chars"])


# ------------------------------------------------------------------ cache I/O
def load_features(out_dir: str | Path, model: str) -> dict:
    """{'train','val','test': query embeddings, 'pool': pool embeddings, 'pool_table': DataFrame}"""
    out_dir = Path(out_dir)
    d = {s: np.load(out_dir / model / f"queries_{s}.npy") for s in SPLITS}
    d["pool"] = np.load(out_dir / model / "pool.npy")
    d["pool_table"] = pd.read_parquet(out_dir / "pool.parquet")
    return d


# ------------------------------------------------------------------ retrieval quality (vs BM25 baseline)
def retrieval_report(q_emb, q_df: pd.DataFrame, kb_emb, kb_intents) -> dict[str, float]:
    """intent_hit_at_1/5 + MRR on in-KB queries (label_rule != R3), same code as the baseline."""
    in_kb = (q_df["label_rule"] != "R3").to_numpy()
    sims = q_emb[in_kb] @ kb_emb.T
    ranked = np.asarray(kb_intents)[np.argsort(-sims, axis=1, kind="stable")]
    ranks = first_hit_ranks(ranked, q_df["intent"].to_numpy()[in_kb])
    return {k: round(v, 6) for k, v in retrieval_metrics(ranks).items()}


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny run in a temp dir, nothing tracked")
    args = ap.parse_args(argv)

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    seed, cfg = params["seed"], params["features"]
    splits_dir = Path(cfg["splits_dir"])
    data = {s: pd.read_parquet(splits_dir / f"{s}.parquet") for s in SPLITS}
    kb = pd.read_parquet(cfg["kb"])
    validated = pd.read_parquet(cfg["validated"])
    excluded = out_of_kb_intents(load_label_config(cfg["labels"]))

    pool = kb if cfg["kb_pool"] == "kb" else build_kb(data["train"], validated, excluded, 10**9, seed)
    pool = pool[["kb_id", "intent", "text", "row_id"]].reset_index(drop=True)
    if not set(kb["row_id"]) <= set(pool["row_id"]):
        raise SystemExit("features: kb.parquet is not a subset of the pool; rebuild the KB (dvc repro build_kb)")

    out_dir = Path(cfg["output_dir"])
    if args.smoke:
        data = {s: df.head(200) for s, df in data.items()}
        pool = pool.groupby("intent", group_keys=False).head(20).reset_index(drop=True)
        kb = kb[kb["row_id"].isin(pool["row_id"])]
        out_dir = Path(tempfile.mkdtemp(prefix="features_smoke_"))
        print(f"features: SMOKE run -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(seed)

    pool[["kb_id", "intent", "row_id"]].to_parquet(out_dir / "pool.parquet", index=False)
    kb_in_pool = pool["row_id"].isin(kb["row_id"]).to_numpy()
    print(f"features: pool {len(pool)} entries ({int(kb_in_pool.sum())} are kb.parquet), "
          f"queries {', '.join(f'{s} {len(d)}' for s, d in data.items())}")

    report, meta = {}, {}
    for name, m in cfg["embedding_models"].items():
        revision = check_revision(name, m["revision"])
        t0 = time.time()
        model = SentenceTransformer(m["hf_id"], revision=revision, device=cfg["device"])
        model.max_seq_length = int(cfg["max_seq_length"])
        (out_dir / name).mkdir(exist_ok=True)
        emb = {s: encode(model, df["query"], m.get("query_prefix", ""), cfg["batch_size"])
               for s, df in data.items()}
        pool_emb = encode(model, pool["text"], "", cfg["batch_size"])
        for s, e in emb.items():
            np.save(out_dir / name / f"queries_{s}.npy", e)
        np.save(out_dir / name / "pool.npy", pool_emb)

        kb_emb, kb_int = pool_emb[kb_in_pool], pool["intent"].to_numpy()[kb_in_pool]
        report[name] = {s: retrieval_report(emb[s], data[s], kb_emb, kb_int) for s in ("val", "test")}
        meta[name] = {"hf_id": m["hf_id"], "revision": revision, "dim": int(pool_emb.shape[1]),
                      "max_seq_length": int(cfg["max_seq_length"])}
        print(f"features: {name}: {time.time() - t0:.0f}s, dim {pool_emb.shape[1]}, "
              f"val hit@1 {report[name]['val']['intent_hit_at_1']:.4f} "
              f"hit@5 {report[name]['val']['intent_hit_at_5']:.4f} mrr {report[name]['val']['mrr']:.4f}")

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    report["kb_entries"], report["pool_entries"] = int(kb_in_pool.sum()), int(len(pool))
    if not args.smoke:
        mpath = Path(cfg["metrics"])
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"features: retrieval metrics -> {mpath}")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())