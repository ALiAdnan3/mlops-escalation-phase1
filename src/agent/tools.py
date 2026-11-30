"""Tools the support agent may call, with their JSON schemas (OpenAI function-calling format).

Real deployments would call an order system and a helpdesk (Zendesk, Jira Service Management...).
Here they are small local stand-ins with the same shape, so the agent, its evals and its metrics are
real while no external account is needed:
  search_kb       retrieval over the knowledge base, using the escalation model's own embedder
  lookup_order    a deterministic mock order store (status derived from the order id)
  create_ticket   appends to a JSONL "helpdesk" (TICKETS_PATH) and returns the ticket id
Every tool returns a JSON-serialisable dict and never raises for bad input: the error goes back to
the LLM as data, so it can recover (ask the customer for a valid order number, for example).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path

ORDER_STATUSES = ["processing", "shipped", "out for delivery", "delivered", "delayed"]
ORDER_ID = re.compile(r"^[A-Za-z0-9-]{4,20}$")
PRIORITIES = {"low", "normal", "high"}
log = logging.getLogger("agent.tools")
_ticket_lock = threading.Lock()

SPECS = [
    {"type": "function", "function": {
        "name": "search_kb",
        "description": "Search the support knowledge base. Use it before answering any how-to or policy question.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what to look up, in plain words"}},
            "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": "Get the status of an order by its order number. Only when the customer gives one.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "the order number, e.g. 12345 or AB-1234"}},
            "required": ["order_id"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "create_ticket",
        "description": "Open a ticket for a human agent when the knowledge base can't solve the problem "
                       "or the customer asks for a person.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "one-sentence summary of the problem"},
            "priority": {"type": "string", "enum": ["low", "normal", "high"]}},
            "required": ["summary", "priority"], "additionalProperties": False}}},
]
NAMES = {s["function"]["name"] for s in SPECS}


def search_kb(model, query: str, k: int = 3) -> dict:
    top = model.predict([query[:500]], n_matches=k)[0]["top_matches"]
    return {"results": [{"kb_id": m["kb_id"], "intent": m["intent"], "score": round(m["score"], 3),
                         "text": m["text"]} for m in top]}


def lookup_order(order_id: str) -> dict:
    order_id = str(order_id).strip().lstrip("#")
    if not ORDER_ID.match(order_id):
        return {"error": "invalid order number: ask the customer for the number on their confirmation email"}
    h = int(hashlib.sha256(order_id.encode()).hexdigest(), 16)        # same id -> same answer, always
    status = ORDER_STATUSES[h % len(ORDER_STATUSES)]
    return {"order_id": order_id, "status": status, "eta_days": 0 if status == "delivered" else 1 + h % 5}


def create_ticket(path: str, summary: str, priority: str = "normal", source: str = "agent") -> dict:
    ticket = {"ticket_id": f"T-{uuid.uuid4().hex[:8].upper()}", "ts": time.time(), "priority": priority,
              "summary": summary[:300], "source": source}
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with _ticket_lock, p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket) + "\n")
    except OSError as e:                         # disk full, read-only volume...: report, don't crash the chat
        log.error("helpdesk write failed: %s", type(e).__name__)
        return {"error": "helpdesk unavailable, the ticket could not be created"}
    return {"ticket_id": ticket["ticket_id"], "priority": priority}


def run(name: str, args: dict, model, tickets_path: str) -> dict:
    """Dispatch one tool call. Unknown tools and bad arguments come back as errors, not exceptions."""
    try:
        if name == "search_kb":
            return search_kb(model, str(args["query"]))
        if name == "lookup_order":
            return lookup_order(str(args["order_id"]))
        if name == "create_ticket":
            priority = str(args.get("priority", "normal"))
            if priority not in PRIORITIES:
                return {"error": f"priority must be one of {sorted(PRIORITIES)}"}
            return create_ticket(tickets_path, str(args["summary"]), priority)
        return {"error": f"unknown tool {name}"}
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"bad arguments for {name}: {e}"}
