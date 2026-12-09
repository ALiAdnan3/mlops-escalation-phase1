"""Pin the Python signatures (contracts section 4/5) and the STUB behaviour of the gate (check_parity is real since P2)."""
import inspect
import json
import subprocess
import sys
from pathlib import Path

import fakeredis

from serving import drift, head, reply, telemetry, tools

ROOT = Path(__file__).resolve().parents[2]


def params(fn):
    return list(inspect.signature(fn).parameters)


def test_signatures():
    assert params(telemetry.record_request) == ["redis", "route", "status", "latency_s", "row", "prediction"]
    assert params(telemetry.render_prometheus) == ["redis"]
    assert params(reply.build_reply) == ["prediction", "fields", "tool", "redis", "llm"]
    assert params(tools.run_tool) == ["intent", "escalate", "fields"]
    assert params(tools.create_ticket) == ["redis", "prediction"]
    assert params(head.load_head) == ["redis", "mlflow_client"]
    assert params(head.Head.score) == ["self", "emb", "query"]   # contract change in 2c: score(emb, query)
    assert params(drift.compute_drift) == ["reference", "rows", "psi_alert", "min_features", "rate_shift"]
    d = inspect.signature(drift.compute_drift).parameters
    assert (d["psi_alert"].default, d["min_features"].default, d["rate_shift"].default) == (0.2, 2, 0.10)


def test_drift_small_window_never_alerts():
    out = drift.compute_drift(drift.STUB_REFERENCE, [{"escalate": 1}] * 49)
    assert out["alert"] is False and out["window_size"] == 49


def test_build_reply_shape():
    pred = {"escalate": False, "matches": [{"text": "x"}]}
    out = reply.build_reply(pred, {}, None, fakeredis.FakeRedis(decode_responses=True))
    assert set(out) == {"reply", "reply_path", "fallback_reason"}


def test_tools_contract():
    assert tools.run_tool("track_order", True, {}) is None          # escalated -> no tool
    assert tools.run_tool("no_such_intent", False, {}) is None      # unmapped intent
    t = tools.run_tool("track_order", False, {"order_number": "A1"})
    assert set(t) == {"name", "args", "result", "simulated"} and t["simulated"] is True
    assert isinstance(tools.create_ticket(None, {}), str)


def _run(args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


def test_gate_stub_prints_stub_and_writes_report(tmp_path):
    out = tmp_path / "gate.json"
    r = _run(["-m", "src.gate", "--candidate", "x.joblib", "--benchmark", "b.json", "--out", str(out)])
    assert r.returncode == 0 and "STUB" in r.stdout
    assert json.loads(out.read_text())["stub"] is True


def test_gate_requires_arguments():
    assert _run(["-m", "src.gate"]).returncode == 2


def test_check_parity_is_real_and_reports_missing_inputs(tmp_path):
    r = _run(["scripts/check_parity.py", "--assets", str(tmp_path / "none"), "--head", str(tmp_path / "none.joblib")])
    assert r.returncode == 2 and "ERROR" in r.stderr and "STUB" not in r.stdout + r.stderr
