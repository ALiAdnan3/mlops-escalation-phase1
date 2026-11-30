"""Input + prediction drift on live traffic (Evidently), published to Prometheus via the Pushgateway.

Reference = the champion's own scores on the data its threshold was tuned on (val, plus the shifted val
set after a drift retrain), so "drift" always means "traffic no longer looks like what this model was
tuned for". Current = the last `window` prediction-log records scored by that same model version.

Columns compared: the retrieval features the classifier sees (top1, gap12, mean_topk,
topk_intent_agreement, query_len) and the predicted probability (prediction drift). The prediction log
holds no raw text, so text-level drift is not available by design (privacy, see D25).
Dataset drift = at least `drift_share` of the columns drifted (Evidently's per-column tests).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from src.training.features import SCALAR_FEATURES

COLUMNS = [*SCALAR_FEATURES, "probability"]


def reference_frame(model, val: pd.DataFrame) -> pd.DataFrame:
    from src.monitoring.simulate import shifted_split

    df = val
    if model.meta.get("reference") == "val+shifted":
        df = pd.concat([val, shifted_split(val, "val")], ignore_index=True)
    out = model.score(df["query"].tolist())
    ref = pd.DataFrame(out["features"], columns=SCALAR_FEATURES)
    ref["probability"] = out["prob"]
    return ref


def read_window(path: str | Path, model_version: str, window: int) -> pd.DataFrame:
    """Last `window` records for this model version (older versions scored with a different classifier)."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    with p.open("rb") as f:                       # read only the tail: records are ~350 bytes each
        f.seek(0, 2)
        f.seek(max(0, f.tell() - window * 5 * 1024))
        lines = f.read().decode("utf-8", errors="ignore").splitlines()
    records = []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:                        # cut at the seek point, or the API is mid-write
            continue
        if r.get("model_version") == model_version:
            records.append(r)
    return pd.DataFrame(records[-window:], columns=[*COLUMNS, "ts"])[COLUMNS].astype(float)


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame, drift_share: float,
                  html_path: str | Path | None = None) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    # K-S test (p < 0.05) on purpose: with >1000 reference rows Evidently defaults to a normed Wasserstein
    # distance (threshold 0.1), which flagged ~0.5 of the columns on *clean* 150-200 sample windows. K-S
    # accounts for sample size: clean windows measured 0-0.17 drift share, shifted ones 1.0.
    snapshot = Report([DataDriftPreset(drift_share=drift_share, num_method="ks")]).run(
        current_data=current[COLUMNS], reference_data=reference[COLUMNS])
    metrics = snapshot.dict()["metrics"]
    summary = next(m for m in metrics if m["metric_name"].startswith("DriftedColumnsCount"))["value"]
    columns = {m["config"]["column"]: {"score": float(m["value"]), "method": m["config"]["method"],
                                       "threshold": m["config"]["threshold"]}
               for m in metrics if m["metric_name"].startswith("ValueDrift")}
    if html_path:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
    return {"ts": time.time(), "n_current": len(current), "drift_share": float(summary["share"]),
            "drifted_columns": int(summary["count"]), "detected": float(summary["share"]) >= drift_share,
            "columns": columns}


def push_metrics(gateway: str, result: dict, model_version: str) -> None:
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    reg = CollectorRegistry()
    Gauge("support_drift_share", "Share of monitored columns that drifted", registry=reg).set(result["drift_share"])
    Gauge("support_drift_detected", "1 if dataset drift was detected", registry=reg).set(int(result["detected"]))
    Gauge("support_drift_window_size", "Prediction-log records in the drift window", registry=reg).set(
        result["n_current"])
    Gauge("support_drift_last_run_timestamp_seconds", "When the drift job last ran", registry=reg).set(result["ts"])
    Gauge("support_drift_model_info", "Model version the drift job compared against", ["model_version"],
          registry=reg).labels(model_version).set(1)
    # one group per job: each push replaces the previous one, so a stale "detected" can't linger after a swap.
    # push_to_gateway raises URLError/OSError on network trouble: retry those with backoff.
    from src.common.resilience import retrying
    retrying(attempts=3, base=1.0, cap=5.0, when=lambda e: isinstance(e, OSError))(push_to_gateway)(
        gateway, job="drift_monitor", registry=reg)
