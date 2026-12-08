"""Mock tools on synthetic data (serving/assets/mock_orders.json). Owner: B.

The tool is chosen by RULES, not by the LLM: a fixed intent -> tool map. This keeps tool use
predictable and testable, and means the LLM can never trigger an action by itself.

Rules
  * escalated query            -> no tool (run_tool returns None); the app creates a hand-off ticket
  * intent not in the map      -> no tool
  * no / malformed order number -> the tool still answers, with status "need_order_number" or
                                   "invalid_order_number", so the reply can ask for it
  * every result is marked simulated=True and nothing is changed: cancel_order only reports what
    WOULD happen (a serverless function keeps no state between requests anyway)

Signatures are fixed by docs/contracts.md section 4.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

log = logging.getLogger("serving.tools")

DATA_PATH = Path(__file__).resolve().parent / "assets" / "mock_orders.json"
ORDER_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,19}$")

# Only in-KB, non-escalation intents may map to a tool (checked in tests against configs/*.yaml).
INTENT_TO_TOOL = {
    "track_order": "get_order_status",
    "delivery_period": "get_order_status",
    "cancel_order": "cancel_order",
    "get_refund": "get_refund_status",
    "track_refund": "get_refund_status",
}
CANCELLABLE = {"processing"}


@lru_cache(maxsize=1)
def _orders() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))["orders"]


def normalise_order_number(raw) -> str | None:
    """' a1001 ' -> 'A1001'. None when missing; '' when present but malformed."""
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip().upper().lstrip("#")
    return s if ORDER_RE.match(s) else ""


# ----------------------------------------------------------------------------- the tools
def get_order_status(order: dict) -> dict:
    return {"status": order["status"], "eta": order["eta"], "carrier": order["carrier"], "items": order["items"]}


def cancel_order(order: dict) -> dict:
    if order["status"] in CANCELLABLE:
        return {"status": "cancellation_confirmed", "previous_status": order["status"]}
    reason = {"shipped": "already shipped", "delivered": "already delivered",
              "cancelled": "already cancelled"}.get(order["status"], f"status is {order['status']}")
    return {"status": "cannot_cancel", "previous_status": order["status"], "reason": reason}


def get_refund_status(order: dict) -> dict:
    refund = order.get("refund")
    if not refund:
        return {"status": "no_refund"}
    return {k: refund[k] for k in ("status", "amount", "currency", "requested", "reason") if k in refund}


TOOLS = {"get_order_status": get_order_status, "cancel_order": cancel_order, "get_refund_status": get_refund_status}


# ----------------------------------------------------------------------------- contract functions
def run_tool(intent: str, escalate: bool, fields: dict) -> dict | None:
    """-> {"name", "args", "result", "simulated": True}, or None when escalated / no tool maps. Never raises."""
    name = INTENT_TO_TOOL.get(intent)
    if escalate or name is None:
        return None
    raw = (fields or {}).get("order_number")
    number = normalise_order_number(raw)
    args = {"order_number": number or None}
    try:
        if number is None:
            result = {"status": "need_order_number"}
        elif number == "":
            result = {"status": "invalid_order_number"}
        elif number not in _orders():
            result = {"status": "not_found"}
        else:
            result = TOOLS[name](_orders()[number])
    except Exception:  # broken asset file etc.: degrade, never break the reply
        log.exception("tool %s failed", name)
        result = {"status": "unavailable"}
    return {"name": name, "args": args, "result": result, "simulated": True}


def create_ticket(redis, prediction: dict) -> str:
    """Hand-off ticket for an escalated query (the create_handoff_ticket tool). Returns its id.

    Counts tool:create_handoff_ticket in the metrics hash (1 Redis command); a Redis error never
    stops the ticket id from being returned.
    """
    ticket = f"T-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
    if redis is not None:
        try:
            redis.hincrby("metrics", "tool:create_handoff_ticket", 1)
        except Exception:
            log.exception("ticket counter failed")
    return ticket
