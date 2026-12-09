"""Build the drifted data of the closed loop. Owner: C.

    python scripts/simulate_drift.py [--scenario mixed] [--seed 42]      # defaults: params.yaml `drift`
    dvc repro simulate_drift                                             # the versioned way

Writes to data/drift/ (same columns as the splits, queries transformed, labels unchanged: they follow intent):
  feedback_train.parquet   half of val   -> retrain adds it to the training data
  feedback_val.parquet     other half    -> retrain tunes the threshold on it
  test_drift.parquet       all of test   -> evaluation only, never trained or tuned on
and a manifest, reports/drift_data.json. The val halves share no near-duplicate group.

The text transforms are the ones scripts/simulate_traffic.py (B) replays against the service, imported from
there, so the model is retrained on the same kind of drift the live monitor sees.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILES = {"feedback_train": "feedback_train.parquet", "feedback_val": "feedback_val.parquet",
         "test_drift": "test_drift.parquet"}


def load_transform():
    """-> transform(text, scenario, rng) from scripts/simulate_traffic.py."""
    path = ROOT / "scripts" / "simulate_traffic.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing (B's traffic replay defines the transforms)")
    spec = importlib.util.spec_from_file_location("simulate_traffic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.transform


def halve_by_group(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two halves of similar size in every intent; a group_id is never split between them."""
    rng = np.random.default_rng(seed)
    sides: dict = {}
    for _, part in df.groupby("intent", sort=True):
        sizes = part.groupby("group_id", sort=True).size()
        rows = [0, 0]
        for group in rng.permutation(sizes.index.to_numpy()):
            side = sides.get(group)
            if side is None:
                side = sides[group] = int(rows[1] < rows[0])
            rows[side] += int(sizes[group])
    first = df["group_id"].map(sides) == 0
    return df[first].reset_index(drop=True), df[~first].reset_index(drop=True)


def drift_frame(df: pd.DataFrame, transform, scenario: str, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    out = df.reset_index(drop=True).copy()
    out["query"] = [transform(str(q), scenario, rng) for q in out["query"]]
    return out


def build(val: pd.DataFrame, test: pd.DataFrame, transform, scenario: str, seed: int) -> dict[str, pd.DataFrame]:
    train_half, tune_half = halve_by_group(val, seed)
    sources = {"feedback_train": train_half, "feedback_val": tune_half, "test_drift": test}
    return {name: drift_frame(df, transform, scenario, seed + i) for i, (name, df) in enumerate(sources.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args(argv)

    import yaml
    params = yaml.safe_load(Path(a.params).read_text(encoding="utf-8"))
    cfg, splits = params["drift"], Path(params["features"]["splits_dir"])
    scenario = a.scenario or cfg["scenario"]
    seed = cfg["seed"] if a.seed is None else a.seed
    out_dir = Path(a.out_dir or cfg["output_dir"])
    manifest = Path(a.manifest or cfg["manifest"])

    val, test = (pd.read_parquet(splits / f"{s}.parquet") for s in ("val", "test"))
    frames = build(val, test, load_transform(), scenario, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"scenario": scenario, "seed": seed, "files": {}}
    for name, frame in frames.items():
        frame.to_parquet(out_dir / FILES[name], index=False)
        report["files"][name] = {"rows": len(frame), "escalation_share": round(float(frame["label_escalate"].mean()), 4),
                                 "intents": int(frame["intent"].nunique())}
        print(f"simulate_drift: {out_dir / FILES[name]}: {len(frame)} rows ({scenario}, seed {seed})")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
