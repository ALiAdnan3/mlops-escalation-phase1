"""Replay customer queries against the service, clean or drifted, at a fixed rate. Owner: B.

    python scripts/simulate_traffic.py --url https://<app>.vercel.app --scenario clean --n 100 --rate 5
    python scripts/simulate_traffic.py --url https://<app>.vercel.app --scenario mixed --n 300 --rate 5

The service keeps the last 200 requests in Redis and compares them with the training profile, so ~200
drifted requests move PSI and fire the drift alert in Grafana; clean traffic brings it back.

Scenarios (deterministic for a given --seed): clean, typos (character swaps and drops), shout (upper case
and "!!!"), verbose (long polite padding), slang (texting abbreviations), mixed (one of the four per query).
These are traffic-side transforms for the demo. To replay the exact drifted batch C built for retraining, pass
--source data/drift/<file>.parquet --scenario clean.

Queries come from --source (parquet with a `query` or `instruction` column, or a JSON file like
scripts/assets/canary_queries.json). Default: data/processed/test.parquet when present, else the canary set
(always in git). --route predict (default) never calls OpenAI; --route reply exercises the full reply path
(the service's daily and per-IP caps still apply).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = [ROOT / "data" / "processed" / "test.parquet", ROOT / "scripts" / "assets" / "canary_queries.json"]
SCENARIOS = ("clean", "typos", "shout", "verbose", "slang", "mixed")
MAX_CHARS = 500  # the API rejects longer queries (422)

SLANG = {"you": "u", "your": "ur", "are": "r", "please": "pls", "thanks": "thx", "thank you": "ty",
         "because": "cuz", "what": "wut", "to": "2", "for": "4", "order": "ordr", "know": "kno",
         "want": "wanna", "going to": "gonna", "i am": "im", "can't": "cant", "don't": "dont", "the": "da"}
OPENERS = ["Hello there, I hope you are having a good day and that everything is going well on your side.",
           "Hi, sorry to bother you, I have been trying to sort this out for a while now and I am not sure what to do.",
           "Good morning, I am writing because I have a question that I could not find an answer to on the website."]
CLOSERS = ["Thank you so much in advance for your time and help, I really appreciate it and look forward to your reply.",
           "Please let me know as soon as possible, this matters a lot to me and I would be very grateful.",
           "Many thanks, and have a wonderful rest of your day, I will wait for your answer patiently."]


def typos(text: str, rng: random.Random, p: float = 0.35) -> str:
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < p:
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:] if rng.random() < 0.5 else w[:i] + w[i + 1:]
        out.append(w)
    return " ".join(out)


def shout(text: str, rng: random.Random) -> str:
    return text.upper().rstrip(".?!") + rng.choice(["!!!", "!!!!", "?!?!"])


def verbose(text: str, rng: random.Random) -> str:
    return f"{rng.choice(OPENERS)} {text} {rng.choice(CLOSERS)}"


def slang(text: str, rng: random.Random) -> str:
    t = text.lower()
    for k in sorted(SLANG, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(k)}\b", SLANG[k], t)
    return t + rng.choice(["", " lol", " asap", " plz help"])


TRANSFORMS = {"typos": typos, "shout": shout, "verbose": verbose, "slang": slang}


def transform(text: str, scenario: str, rng: random.Random) -> str:
    if scenario == "clean":
        out = text
    elif scenario == "mixed":
        out = TRANSFORMS[rng.choice(sorted(TRANSFORMS))](text, rng)
    else:
        out = TRANSFORMS[scenario](text, rng)
    return out[:MAX_CHARS]


def load_queries(source: Path | None) -> tuple[list[str], Path]:
    paths = [source] if source else [p for p in DEFAULT_SOURCES if p.exists()]
    if not paths or not paths[0].exists():
        raise FileNotFoundError(f"no query source found ({source or DEFAULT_SOURCES})")
    p = paths[0]
    if p.suffix == ".json":
        rows = json.loads(p.read_text(encoding="utf-8"))
        rows = rows["queries"] if isinstance(rows, dict) else rows
        texts = [r["query"] if isinstance(r, dict) else str(r) for r in rows]
    else:
        import pandas as pd
        df = pd.read_parquet(p)
        col = "query" if "query" in df.columns else "instruction"
        texts = df[col].astype(str).tolist()
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise ValueError(f"{p} has no queries")
    return texts, p


def post(base: str, route: str, query: str, timeout: float = 30.0) -> tuple[int, dict | None, float]:
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "escalation-traffic"}
    if os.environ.get("VERCEL_AUTOMATION_BYPASS_SECRET"):
        headers["x-vercel-protection-bypass"] = os.environ["VERCEL_AUTOMATION_BYPASS_SECRET"]
    req = urllib.request.Request(f"{base.rstrip('/')}/{route}", data=json.dumps({"query": query}).encode(),
                                 method="POST", headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError):
        return 0, None, time.perf_counter() - t0
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return status, body if isinstance(body, dict) else None, time.perf_counter() - t0


def run(base: str, queries: list[str], scenario: str, n: int, rate: float, route: str = "predict",
        seed: int = 0, sender=post, sleep=time.sleep, clock=time.perf_counter, progress: int = 50) -> dict:
    rng = random.Random(seed)
    picks = [transform(rng.choice(queries), scenario, rng) for _ in range(n)]
    statuses: Counter = Counter()
    escalations, latencies, lock = [], [], threading.Lock()
    done = [0]

    def one(q: str) -> None:
        status, body, lat = sender(base, route, q)
        esc = None
        if status == 200 and body is not None:
            esc = (body.get("prediction") or body).get("escalate") if route == "reply" else body.get("escalate")
        with lock:
            statuses[status] += 1
            latencies.append(lat)
            if esc is not None:
                escalations.append(bool(esc))
            done[0] += 1
            if progress and done[0] % progress == 0:
                print(f"  {done[0]}/{n} sent; statuses {dict(statuses)}", flush=True)

    t0 = clock()
    workers = max(4, int(rate * 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, q in enumerate(picks):
            wait = t0 + i / rate - clock()
            if wait > 0:
                sleep(wait)
            pool.submit(one, q)
    lat = sorted(latencies)
    ok = statuses.get(200, 0)
    return {
        "scenario": scenario, "route": route, "n": n, "rate_per_s": rate, "seed": seed,
        "statuses": {str(k): v for k, v in sorted(statuses.items())},
        "error_rate": round(1 - ok / n, 4) if n else 0.0,
        "escalation_rate": round(sum(escalations) / len(escalations), 4) if escalations else None,
        "latency_p50_s": round(lat[len(lat) // 2], 3) if lat else None,
        "latency_p95_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3) if lat else None,
        "duration_s": round(clock() - t0, 1),
        "examples": picks[:3],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--scenario", choices=SCENARIOS, default="clean")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--rate", type=float, default=5.0, help="requests per second")
    ap.add_argument("--route", choices=["predict", "reply"], default="predict")
    ap.add_argument("--source", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.rate <= 0 or a.n <= 0:
        ap.error("--n and --rate must be positive")

    queries, src = load_queries(a.source)
    print(f"traffic: {a.n} x {a.scenario} -> {a.url}/{a.route} at {a.rate}/s ({len(queries)} queries from {src.name})")
    report = run(a.url, queries, a.scenario, a.n, a.rate, a.route, a.seed)
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}))
    for ex in report["examples"]:
        print(f"  e.g. {ex[:110]!r}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if report["error_rate"] > 0.5 else 0


if __name__ == "__main__":
    sys.exit(main())
