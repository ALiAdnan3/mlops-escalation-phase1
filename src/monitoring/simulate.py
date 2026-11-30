"""Drift simulation: a new support channel (SMS / mobile chat) whose customers write differently.

The shift is a deterministic text transform applied to Bitext queries, so labels stay correct (they are a
function of the intent, which the transform does not change):
  - chat-speak substitutions (please -> pls, you -> u, ...),
  - dropped vowels and character typos on a share of the words,
  - lowercase, no punctuation, short chatty prefixes/suffixes ("hey", "asap", "??").

Used in three places:
  make_batch()   a labelled batch from TRAIN rows: "agent-labelled tickets from the new channel" that
                 retraining may learn from;
  shifted_split  the same transform on VAL / TEST with fixed seeds, the shifted evaluation sets the
                 promotion policy uses (never trained on);
  send_traffic() replays shifted (or clean) queries against the live API to trigger the drift alert.

CLI:
  python -m src.monitoring.simulate batch   [--n 3000] [--out data/new_batches]
  python -m src.monitoring.simulate traffic [--n 300] [--clean] [--url http://localhost:8000]
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

CHAT_SPEAK = {"please": "pls", "you": "u", "your": "ur", "are": "r", "thanks": "thx", "thank": "thx",
              "because": "cuz", "what": "wat", "want": "wanna", "going to": "gonna", "to": "2",
              "for": "4", "okay": "ok", "really": "rly", "message": "msg", "account": "acct",
              "information": "info", "tomorrow": "tmrw", "need": "ned", "order": "ordr"}
PREFIXES = ["hey ", "hi ", "yo ", "hello?? ", "", "", ""]
SUFFIXES = [" asap", " pls", " ??", " thx", " now", "", ""]
SEEDS = {"batch": 1001, "val": 2002, "test": 3003, "traffic": 4004}


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["drop", "swap", "double"])
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "swap":
        return word[:i - 1] + word[i] + word[i - 1] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def _no_vowels(word: str) -> str:
    return word[0] + re.sub(r"[aeiou]", "", word[1:]) if len(word) > 4 else word


def shift_query(text: str, rng: random.Random, noise: float = 0.35) -> str:
    s = re.sub(r"\{\{[^}]*\}\}", "", text.lower())          # the new channel has no template placeholders
    s = re.sub(r"[^\w\s']", " ", s)
    for phrase, short in CHAT_SPEAK.items():
        s = re.sub(rf"\b{phrase}\b", short, s)
    words = []
    for w in s.split():
        r = rng.random()
        words.append(_typo(w, rng) if r < noise / 2 else _no_vowels(w) if r < noise else w)
    return (rng.choice(PREFIXES) + " ".join(words) + rng.choice(SUFFIXES)).strip()


def shifted_split(df: pd.DataFrame, which: str) -> pd.DataFrame:
    rng = random.Random(SEEDS[which])
    out = df.copy()
    out["query"] = [shift_query(q, rng) for q in out["query"]]
    return out


def make_batch(train: pd.DataFrame, n: int, out_dir: str | Path) -> Path:
    sample = train.sample(n=min(n, len(train)), random_state=SEEDS["batch"])
    batch = shifted_split(sample, "batch")[["query", "intent", "label_escalate", "label_rule"]]
    out = Path(out_dir) / f"batch_{time.strftime('%Y%m%d_%H%M%S')}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    batch.to_parquet(out, index=False)
    return out


def send_traffic(url: str, queries: list[str], delay_s: float) -> dict:
    import httpx

    counts = {"ok": 0, "escalate": 0, "error": 0}
    with httpx.Client(base_url=url, timeout=10) as client:
        for q in queries:
            try:
                r = client.post("/v1/escalation", json={"query": q[:500], "explain": False})
                r.raise_for_status()
                counts["ok"] += 1
                counts["escalate"] += int(r.json()["escalate"])
            except Exception:
                counts["error"] += 1
            time.sleep(delay_s)
    return counts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["batch", "traffic"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default="data/new_batches")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--clean", action="store_true", help="send unshifted test queries (no drift)")
    ap.add_argument("--delay", type=float, default=0.05)
    ap.add_argument("--splits-dir", default="data/processed")
    args = ap.parse_args(argv)
    processed = Path(args.splits_dir)

    if args.mode == "batch":
        path = make_batch(pd.read_parquet(processed / "train.parquet"), args.n or 3000, args.out)
        print(f"simulate: wrote labelled shifted batch -> {path}")
        return 0
    source = pd.read_parquet(processed / "test.parquet").sample(n=args.n or 300, random_state=SEEDS["traffic"])
    queries = source["query"].tolist() if args.clean else shifted_split(source, "traffic")["query"].tolist()
    print(f"simulate: sending {len(queries)} {'clean' if args.clean else 'shifted'} queries to {args.url}")
    print(send_traffic(args.url, queries, args.delay))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
