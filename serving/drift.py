"""Drift statistics. Owner: C.

STUB: right output shape, no statistics yet (PSI/KS arrive in task 4).
"""
from __future__ import annotations

from datetime import datetime, timezone

FEATURES = ["qlen_tokens", "qlen_chars", "top1", "gap12", "probability"]
MIN_ROWS = 50

STUB_REFERENCE = {
    "version": 1,
    "n": 0,
    "escalation_rate": 0.26,
    "features": {f: {"edges": [], "ref_frac": []} for f in FEATURES},
}


def compute_drift(reference: dict, rows: list[dict], psi_alert: float = 0.2,
                  min_features: int = 2, rate_shift: float = 0.10) -> dict:
    """STUB. Contract: docs/contracts.md section 5. Fewer than 50 rows -> alert False."""
    ref_rate = float(reference.get("escalation_rate", 0.0))
    cur_rate = sum(r.get("escalate", 0) for r in rows) / len(rows) if rows else 0.0
    return {
        "window_size": len(rows),
        "features": {f: {"psi": 0.0, "ks_p": 1.0, "drifted": False} for f in reference.get("features", {})},
        "escalation_rate": {"reference": ref_rate, "current": cur_rate, "shift": cur_rate - ref_rate},
        "alert": False,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
