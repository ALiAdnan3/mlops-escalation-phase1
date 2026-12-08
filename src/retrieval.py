"""Retrieval features against a KB: numpy only (no pandas, yaml, torch), so the serving bundle can import it.

`retrieval_features` is a verbatim copy of src.features.retrieval_features and `length_features` a
pandas-free equivalent of src.features.length_features; tests/test_retrieval_parity.py pins both to the
training-path versions. Any change here must be made in src/features.py too (and the other way round).
"""
from __future__ import annotations

import numpy as np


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
    q = [str(x) for x in queries]
    return (np.array([[len(s.split()), len(s)] for s in q], dtype=np.float32).reshape(len(q), 2),
            ["qlen_tokens", "qlen_chars"])
