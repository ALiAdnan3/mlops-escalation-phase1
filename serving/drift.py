"""Drift statistics: the last requests compared with a reference profile of clean traffic. Owner: C.

    profile  per feature: quantile bin edges and the share of reference rows in each bin, plus the reference
             escalation rate. Built by scripts/build_reference.py into serving/assets/reference.json.
    live     the Redis list `window` (last 200 request rows, see make_row).
    alert    at least `min_features` features with PSI > `psi_alert`, or the escalation rate moved by more
             than `rate_shift`. Never with fewer than MIN_ROWS rows.

numpy only: this module runs inside the serving bundle.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REFERENCE_PATH = Path(__file__).parent / "assets" / "reference.json"
FEATURES = ["qlen_tokens", "qlen_chars", "top1", "gap12", "probability"]
MIN_ROWS = 50
N_BINS = 10
EPS = 1e-4          # floor for empty bins, so PSI stays finite

STUB_REFERENCE = {      # used while no profile file exists: nothing is compared, nothing can alert on features
    "version": 1,
    "n": 0,
    "escalation_rate": 0.26,
    "features": {f: {"edges": [], "ref_frac": []} for f in FEATURES},
}


def make_row(query: str, scored: dict, ts: int) -> dict:
    """One window row (contracts section 5) from a query and its Head.score output. The app and the
    reference builder both use this, so live and reference values are computed and rounded the same way."""
    top = scored["matches"]
    return {"ts": ts, "qlen_tokens": len(query.split()), "qlen_chars": len(query), "top1": top[0]["score"],
            "gap12": round(top[0]["score"] - top[1]["score"], 4), "probability": scored["probability"],
            "escalate": int(scored["escalate"])}


def _fractions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of values per bin; bin i holds edges[i-1] <= v < edges[i] (len(edges) + 1 bins)."""
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def build_reference(rows: list[dict], n_bins: int = N_BINS) -> dict:
    if len(rows) < MIN_ROWS:
        raise ValueError(f"a reference profile needs at least {MIN_ROWS} rows, got {len(rows)}")
    features = {}
    for name in FEATURES:
        values = np.array([r[name] for r in rows], dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1], method="lower"))
        edges = edges[edges > values.min()]                  # an edge at the minimum leaves an empty bin
        features[name] = {"edges": [float(e) for e in edges],
                          "ref_frac": [round(float(x), 6) for x in _fractions(values, edges)]}
    return {"version": 1, "n": len(rows),
            "escalation_rate": round(float(np.mean([r["escalate"] for r in rows])), 6), "features": features}


def load_reference(path: str | Path | None = None) -> dict:
    """The profile the live window is compared with: serving/assets/reference.json, or the empty
    STUB_REFERENCE when that file is missing or unreadable. Never raises."""
    p = Path(path) if path else REFERENCE_PATH
    try:
        ref = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(ref, dict) and ref.get("features"):
            return ref
    except (OSError, ValueError):
        pass
    return STUB_REFERENCE


def psi(ref_frac, cur_frac) -> float:
    """Population stability index between two binned distributions."""
    r = np.clip(np.asarray(ref_frac, dtype=float), EPS, None)
    c = np.clip(np.asarray(cur_frac, dtype=float), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_p_value(ref_frac, cur_frac, n_ref: int, n_cur: int) -> float:
    """Approximate two-sample Kolmogorov-Smirnov p-value from the binned CDFs (asymptotic series).
    Binning can only shrink the distance, so this errs towards "no difference". Informative only."""
    d = float(np.abs(np.cumsum(ref_frac) - np.cumsum(cur_frac)).max())
    lam = d * math.sqrt(n_ref * n_cur / (n_ref + n_cur))
    if lam < 0.2:
        return 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * (k * lam) ** 2) for k in range(1, 101))
    return float(min(max(p, 0.0), 1.0))


def compute_drift(reference: dict, rows: list[dict], psi_alert: float = 0.2,
                  min_features: int = 2, rate_shift: float = 0.10) -> dict:
    """-> {"window_size", "features": {name: {psi, ks_p, drifted}}, "escalation_rate": {reference, current,
    shift}, "alert", "checked_at"} (contracts section 5). Rows lacking a value are ignored for that value."""
    ref_rate = float(reference.get("escalation_rate", 0.0))
    enough = len(rows) >= MIN_ROWS
    features = {}
    for name, ref in reference.get("features", {}).items():
        result = {"psi": 0.0, "ks_p": 1.0, "drifted": False}
        values = np.array([r[name] for r in rows if isinstance(r.get(name), (int, float))], dtype=float)
        if len(values) >= MIN_ROWS and len(ref.get("ref_frac", [])) == len(ref.get("edges", [])) + 1:
            cur = _fractions(values, np.asarray(ref["edges"], dtype=float))
            score = psi(ref["ref_frac"], cur)
            result = {"psi": round(score, 4),
                      "ks_p": ks_p_value(ref["ref_frac"], cur, int(reference.get("n", 0)) or 1, len(values)),
                      "drifted": bool(score > psi_alert)}
        features[name] = result
    flags = [r["escalate"] for r in rows if isinstance(r.get("escalate"), (int, float))]
    cur_rate = float(np.mean(flags)) if flags else 0.0
    shift = cur_rate - ref_rate if flags else 0.0
    alert = enough and (sum(f["drifted"] for f in features.values()) >= min_features or abs(shift) > rate_shift)
    return {
        "window_size": len(rows),
        "features": features,
        "escalation_rate": {"reference": ref_rate, "current": round(cur_rate, 4), "shift": round(shift, 4)},
        "alert": bool(alert),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
