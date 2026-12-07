"""Mock tools. Owner: B (this file is C's STUB; B replaces it whole).

Signatures are fixed by docs/contracts.md section 4.
"""
from __future__ import annotations

import uuid

_INTENT_TO_TOOL = {
    "track_order": "get_order_status",
    "cancel_order": "cancel_order",
    "track_refund": "get_refund_status",
    "get_refund": "get_refund_status",
}


def run_tool(intent: str, escalate: bool, fields: dict) -> dict | None:
    """STUB. None when escalated or no tool maps to the intent."""
    name = _INTENT_TO_TOOL.get(intent)
    if escalate or name is None:
        return None
    args = {"order_number": (fields or {}).get("order_number")}
    return {"name": name, "args": args, "result": {"status": "shipped"}, "simulated": True}


def create_ticket(redis, prediction: dict) -> str:
    """STUB. Returns a ticket id."""
    return f"T-{uuid.uuid4().hex[:8]}"
