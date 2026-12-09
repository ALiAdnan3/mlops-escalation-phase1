"""Build the drift reference profile: clean val queries through the serving path. Owner: C.

    python scripts/build_reference.py [--out serving/assets/reference.json]

Val rows, not train: the model was fitted on train, so its probabilities there are not what new traffic gives.
Queries are encoded with the ONNX encoder that serves, so live and reference values come from the same code
(rebuild after changing the encoder or the champion head). On Windows run it in Docker. Needs `dvc pull`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows_for(head, queries: list[str], emb) -> list[dict]:
    """Window rows for `queries`, exactly as the app would record them."""
    from serving.drift import make_row

    return [make_row(q, s, 0) for q, s in zip(queries, head.score_batch(queries, emb))]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", default="models/escalation_model.joblib")
    ap.add_argument("--assets", default="serving/assets", help="folder with the ONNX encoder")
    ap.add_argument("--data", default="data/processed/val.parquet")
    ap.add_argument("--out", default="serving/assets/reference.json")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))

    import joblib
    import pandas as pd

    from serving.drift import build_reference
    from serving.onnx_encoder import META_FILE, OnnxEncoder

    head = joblib.load(a.head)
    queries = pd.read_parquet(a.data)["query"].astype(str).tolist()
    encoder = OnnxEncoder.from_dir(a.assets)
    reference = build_reference(rows_for(head, queries, encoder.encode(queries)))
    meta = json.loads((Path(a.assets) / META_FILE).read_text(encoding="utf-8"))
    reference["source"] = {"split": Path(a.data).stem, "head_threshold": round(float(head.threshold), 6),
                           "encoder_sha256": meta["sha256"]["encoder.onnx"]}
    Path(a.out).write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"build_reference: {a.out} from {reference['n']} rows, escalation rate "
          f"{reference['escalation_rate']:.4f}, bins "
          + ", ".join(f"{k}={len(v['ref_frac'])}" for k, v in reference["features"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
