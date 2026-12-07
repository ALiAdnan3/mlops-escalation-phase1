"""Redis metrics and Prometheus rendering. Owner: B (this file is C's STUB; B replaces it whole).

Signatures are fixed by docs/contracts.md section 4.
"""
from __future__ import annotations

import json


def record_request(redis, route: str, status: int, latency_s: float,
                   row: dict | None = None, prediction: dict | None = None) -> None:
    """STUB: counts requests per route/status, pushes the drift row to `window` (newest first, 200 max)."""
    if redis is None:
        return
    redis.hincrby("metrics", f"req:{route}:{status}", 1)
    if prediction is not None:
        redis.hincrby("metrics", "pred:escalate" if prediction.get("escalate") else "pred:keep", 1)
    if row is not None:
        redis.lpush("window", json.dumps(row))
        redis.ltrim("window", 0, 199)


def render_prometheus(redis) -> str:
    """STUB: Prometheus text exposition."""
    return "# STUB telemetry: render_prometheus not implemented\n"
