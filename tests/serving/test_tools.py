"""serving/tools.py: intent -> tool rules and the mock tools. Owner: B."""
import re
from pathlib import Path

import fakeredis
import pytest
import yaml

from serving import tools

ROOT = Path(__file__).resolve().parents[2]
LABELS = yaml.safe_load((ROOT / "configs" / "labels.yaml").read_text(encoding="utf-8"))
SCHEMA = yaml.safe_load((ROOT / "configs" / "schema.yaml").read_text(encoding="utf-8"))
ESCALATION_INTENTS = {i for rule in LABELS["rules"].values() for i in rule}   # R1, R2, R3


def test_map_only_uses_real_non_escalation_intents():
    for intent, name in tools.INTENT_TO_TOOL.items():
        assert intent in SCHEMA["intents"], intent                 # a real Bitext intent
        assert intent not in ESCALATION_INTENTS, intent            # never a tool for R1/R2/R3
        assert name in tools.TOOLS


@pytest.mark.parametrize("intent", sorted(ESCALATION_INTENTS))
def test_escalation_intents_never_call_a_tool(intent):
    assert tools.run_tool(intent, False, {"order_number": "A1001"}) is None


@pytest.mark.parametrize("intent", sorted(tools.INTENT_TO_TOOL))
def test_escalated_query_never_calls_a_tool(intent):
    assert tools.run_tool(intent, True, {"order_number": "A1001"}) is None


def test_unmapped_intent_returns_none():
    assert tools.run_tool("check_invoice", False, {"order_number": "A1001"}) is None


def test_order_status():
    t = tools.run_tool("track_order", False, {"order_number": "A1002"})
    assert t == {"name": "get_order_status", "args": {"order_number": "A1002"}, "simulated": True,
                 "result": {"status": "shipped", "eta": "2026-12-09", "carrier": "DHL",
                            "items": ["usb-c hub", "hdmi cable"]}}


@pytest.mark.parametrize("number,status", [("A1001", "cancellation_confirmed"), ("A1002", "cannot_cancel"),
                                           ("A1003", "cannot_cancel"), ("A1005", "cannot_cancel")])
def test_cancel_only_while_processing(number, status):
    assert tools.run_tool("cancel_order", False, {"order_number": number})["result"]["status"] == status


def test_cancel_does_not_change_the_data():
    before = tools.run_tool("track_order", False, {"order_number": "A1001"})["result"]["status"]
    tools.run_tool("cancel_order", False, {"order_number": "A1001"})
    assert tools.run_tool("track_order", False, {"order_number": "A1001"})["result"]["status"] == before


@pytest.mark.parametrize("number,status", [("A1001", "no_refund"), ("A1003", "requested"), ("A1004", "approved"),
                                           ("A1005", "paid"), ("A1008", "rejected")])
def test_refund_status(number, status):
    r = tools.run_tool("track_refund", False, {"order_number": number})["result"]
    assert r["status"] == status
    if status == "rejected":
        assert "reason" in r


@pytest.mark.parametrize("fields,status,arg", [
    ({}, "need_order_number", None), (None, "need_order_number", None), ({"order_number": "  "}, "need_order_number", None),
    ({"order_number": "drop table; --"}, "invalid_order_number", None), ({"order_number": "Z9999"}, "not_found", "Z9999"),
    ({"order_number": " #a1002 "}, "shipped", "A1002"),
])
def test_order_number_handling(fields, status, arg):
    t = tools.run_tool("track_order", False, fields)
    assert t["result"]["status"] == status and t["args"]["order_number"] == arg and t["simulated"] is True


def test_broken_asset_degrades_instead_of_raising(monkeypatch, tmp_path):
    bad = tmp_path / "orders.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(tools, "DATA_PATH", bad)
    tools._orders.cache_clear()
    try:
        assert tools.run_tool("track_order", False, {"order_number": "A1001"})["result"] == {"status": "unavailable"}
    finally:
        tools._orders.cache_clear()


def test_mock_data_is_consistent():
    for number, order in tools._orders().items():
        assert tools.ORDER_RE.match(number)
        assert order["status"] in {"processing", "shipped", "delivered", "cancelled"}
        if order["refund"]:
            assert order["refund"]["status"] in {"requested", "approved", "paid", "rejected"}


def test_create_ticket_format_and_counter():
    r = fakeredis.FakeRedis(decode_responses=True)
    ids = {tools.create_ticket(r, {"escalate": True}) for _ in range(20)}
    assert len(ids) == 20 and all(re.fullmatch(r"T-\d{8}-[0-9A-F]{6}", i) for i in ids)
    assert r.hget("metrics", "tool:create_handoff_ticket") == "20"


def test_create_ticket_survives_redis_errors():
    class Broken:
        def hincrby(self, *a):
            raise ConnectionError("down")
    assert tools.create_ticket(Broken(), {}).startswith("T-")
    assert tools.create_ticket(None, {}).startswith("T-")
