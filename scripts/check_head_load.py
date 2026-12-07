"""Check that the registered head loads and scores the same under the serving Python. Owner: B.

Training runs on Python 3.11, Vercel serves on 3.12. A joblib pickle can fail to load (or score
differently) when library versions differ, so CI probes the head on both sides and compares:

    python scripts/check_head_load.py dump    --model models/escalation_model.joblib --out head_probe.json  # 3.11
    python scripts/check_head_load.py compare --model models/escalation_model.joblib --probe head_probe.json  # 3.12

The probe scores the first N knowledge-base embeddings stored inside the head as if they were query
embeddings, so no encoder (torch / ONNX) is needed: it exercises unpickling, the retrieval features and the
classifier. Exit 0 pass, 1 mismatch or load failure.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

N_PROBE = 64
TOL = 1e-6


def probe(model_path: str, n: int = N_PROBE) -> dict:
    import joblib
    import numpy as np
    import sklearn

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the pickle references src.model
    model = joblib.load(model_path)
    kb = np.asarray(model.kb_emb, dtype=np.float32)
    emb = kb[: min(n, len(kb))]
    texts = [f"probe {i}" for i in range(len(emb))]
    proba = np.asarray(model.predict_proba(texts, emb=emb), dtype=float)
    if proba.ndim == 2:
        proba = proba[:, 1]  # probability of the escalate class
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "class": type(model).__name__,
        "threshold": float(model.threshold),
        "n": len(emb),
        "proba": [float(p) for p in proba],
    }


def compare(ref: dict, cur: dict, tol: float = TOL) -> list[str]:
    errs = []
    for key in ("class", "threshold", "n"):
        if ref.get(key) != cur.get(key):
            errs.append(f"{key}: {ref.get(key)!r} vs {cur.get(key)!r}")
    a, b = ref.get("proba", []), cur.get("proba", [])
    if len(a) != len(b):
        errs.append(f"probe length {len(a)} vs {len(b)}")
    else:
        diff = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        if diff > tol:
            errs.append(f"max probability difference {diff:.2e} > {tol:.0e}")
        thr = ref.get("threshold", 0.5)
        flips = sum((x >= thr) != (y >= thr) for x, y in zip(a, b))
        if flips:
            errs.append(f"{flips} decision(s) flipped")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["dump", "compare"])
    ap.add_argument("--model", default="models/escalation_model.joblib")
    ap.add_argument("--out", default="head_probe.json", help="dump: where to write the probe")
    ap.add_argument("--probe", default="head_probe.json", help="compare: the probe written by dump")
    a = ap.parse_args(argv)
    try:
        cur = probe(a.model)
    except Exception as e:  # load failure is the main thing this check exists to catch
        print(f"FAIL: could not load/score {a.model} on Python {platform.python_version()}: "
              f"{type(e).__name__}: {e}")
        return 1
    print(f"loaded {cur['class']} on Python {cur['python']} (numpy {cur['numpy']}, sklearn {cur['sklearn']}), "
          f"threshold {cur['threshold']:.3f}, {cur['n']} probe rows")
    if a.mode == "dump":
        Path(a.out).write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        print(f"probe -> {a.out}")
        return 0
    ref = json.loads(Path(a.probe).read_text(encoding="utf-8"))
    errs = compare(ref, cur)
    if errs:
        print(f"FAIL vs Python {ref.get('python')}: " + "; ".join(errs))
        return 1
    print(f"PASS: identical decisions and probabilities within {TOL:.0e} of Python {ref.get('python')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
