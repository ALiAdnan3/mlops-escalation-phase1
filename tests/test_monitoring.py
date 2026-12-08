"""monitoring/: configs, dashboard and the alert dispatcher (B). promtool/amtool and the live stack run in
.github/workflows/monitoring.yml; these checks need no Docker."""
from __future__ import annotations

import importlib.util
import json
import re
import socket
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "monitoring"

spec = importlib.util.spec_from_file_location("dispatcher", MON / "dispatcher" / "dispatcher.py")
dispatcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatcher)


def contract_metrics() -> set[str]:
    text = (ROOT / "docs" / "contracts.md").read_text(encoding="utf-8")
    names = set(re.findall(r"`(app_[a-z_]+)", text))
    names |= {f"app_request_latency_seconds_{s}" for s in ("bucket", "sum", "count")}
    return names | {"app_metrics_redis_up", "up", "ALERTS"}


def metrics_in(expr: str) -> set[str]:
    words = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?=\{|\)|\s*==|\s*\[|$)", expr))
    funcs = {"sum", "rate", "increase", "max", "min", "histogram_quantile", "clamp_min", "by", "le"}
    return {w for w in words if (w.startswith("app_") or w in {"up", "ALERTS"}) and w not in funcs}


# ---------------------------------------------------------------- compose
def compose() -> dict:
    return yaml.safe_load((MON / "docker-compose.yml").read_text(encoding="utf-8"))


def test_images_pinned_and_ports_local_only():
    for name, svc in compose()["services"].items():
        image = svc["image"]
        assert ":" in image and not image.endswith(":latest"), f"{name}: pin the image tag"
        for port in svc.get("ports", []):
            assert port.startswith("127.0.0.1:"), f"{name}: publish on localhost only ({port})"


def test_mounted_config_files_exist():
    for svc in compose()["services"].values():
        for vol in svc.get("volumes", []):
            src = vol.split(":")[0]
            if src.startswith("./"):
                assert (MON / src).exists(), src


def test_compose_requires_target_and_token_and_has_no_secrets():
    text = (MON / "docker-compose.yml").read_text(encoding="utf-8")
    assert "${APP_HOST:?" in text and "${METRICS_TOKEN:?" in text
    assert not re.search(r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_\w{20,})", text)
    env_example = (MON / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^METRICS_TOKEN=$", env_example, re.M) and re.search(r"^GH_DISPATCH_PAT=$", env_example, re.M)


def test_real_env_file_is_gitignored():
    import subprocess
    r = subprocess.run(["git", "check-ignore", "-q", "monitoring/.env"], cwd=ROOT)
    assert r.returncode == 0


# ---------------------------------------------------------------- prometheus
def rendered_prometheus(interval: str = "60s", timeout: str = "10s") -> dict:
    t = (MON / "prometheus" / "prometheus.yml.tmpl").read_text(encoding="utf-8")
    for k, v in {"__APP_HOST__": "app.example", "__APP_SCHEME__": "https", "__SCRAPE_INTERVAL__": interval,
                 "__SCRAPE_TIMEOUT__": timeout}.items():
        t = t.replace(k, v)
    assert "__" not in re.sub(r"#.*", "", t), "unrendered placeholder"
    return yaml.safe_load(t)


def test_scrape_uses_bearer_token_file():
    cfg = rendered_prometheus()
    job = cfg["scrape_configs"][0]
    assert job["job_name"] == "escalation" and job["metrics_path"] == "/metrics"
    assert job["authorization"] == {"type": "Bearer", "credentials_file": "/tmp/metrics_token"}
    assert cfg["global"]["scrape_interval"] == "60s"
    assert cfg["rule_files"] == ["/etc/prometheus/alerts.yml"]
    assert cfg["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]


def alert_rules() -> dict[str, dict]:
    doc = yaml.safe_load((MON / "prometheus" / "alerts.yml").read_text(encoding="utf-8"))
    return {r["alert"]: r for g in doc["groups"] for r in g["rules"]}


def test_alert_rules_match_the_plan():
    rules = alert_rules()
    assert set(rules) == {"HighErrorRate", "HighLatencyP95", "DriftDetected", "ServiceDown", "MetricsStoreDown"}
    assert "> 0.05" in rules["HighErrorRate"]["expr"] and rules["HighErrorRate"]["for"] == "2m"
    assert "histogram_quantile(0.95" in rules["HighLatencyP95"]["expr"] and "> 1.5" in rules["HighLatencyP95"]["expr"]
    assert rules["DriftDetected"]["for"] == "3m" and rules["DriftDetected"]["labels"]["action"] == "retrain"
    for name, r in rules.items():
        assert r["labels"]["severity"] in {"warning", "page"} and r["annotations"]["summary"], name


def test_alert_unit_tests_cover_every_rule():
    tests = yaml.safe_load((MON / "prometheus" / "alerts_test.yml").read_text(encoding="utf-8"))
    tested = {c["alertname"] for t in tests["tests"] for c in t["alert_rule_test"] if c["exp_alerts"]}
    assert tested == set(alert_rules())


def test_queries_use_only_contract_metrics():
    known = contract_metrics()
    exprs = [r["expr"] for r in alert_rules().values()]
    dash = json.loads((MON / "grafana" / "dashboards" / "escalation.json").read_text(encoding="utf-8"))
    exprs += [t["expr"] for p in dash["panels"] for t in p["targets"]]
    used = set().union(*(metrics_in(e) for e in exprs))
    assert used, "parser found no metrics"
    assert used <= known, used - known


def _seconds(d: str) -> int:
    return int(d[:-1]) * {"s": 1, "m": 60}[d[-1]]


def test_default_timeout_fits_every_documented_interval():
    """Prometheus refuses to start when scrape_timeout > scrape_interval (this broke the first CI run)."""
    compose_text = (MON / "docker-compose.yml").read_text(encoding="utf-8")
    timeout = re.search(r"SCRAPE_TIMEOUT:-(\d+[sm])", compose_text).group(1)
    wf = (ROOT / ".github" / "workflows" / "monitoring.yml").read_text(encoding="utf-8")
    ci_interval = re.search(r"SCRAPE_INTERVAL=(\d+[sm])", wf).group(1)
    ci_timeout = re.search(r"SCRAPE_TIMEOUT=(\d+[sm])", wf).group(1)
    for interval in ("60s", "15s"):                      # normal, and while recording
        cfg = rendered_prometheus(interval, timeout)
        assert _seconds(cfg["global"]["scrape_timeout"]) <= _seconds(cfg["global"]["scrape_interval"])
    assert _seconds(ci_timeout) <= _seconds(ci_interval)


# ---------------------------------------------------------------- alertmanager
def test_retrain_alerts_route_to_dispatcher():
    am = yaml.safe_load((MON / "alertmanager" / "alertmanager.yml").read_text(encoding="utf-8"))
    route = am["route"]["routes"][0]
    assert route["matchers"] == ['action = "retrain"']
    recv = {r["name"]: r for r in am["receivers"]}[route["receiver"]]
    assert recv["webhook_configs"][0]["url"] == "http://dispatcher:8080/alert"
    assert "dispatcher" in compose()["services"]


# ---------------------------------------------------------------- grafana
def test_dashboard_layout_and_datasource():
    dash = json.loads((MON / "grafana" / "dashboards" / "escalation.json").read_text(encoding="utf-8"))
    ds = yaml.safe_load((MON / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text(encoding="utf-8"))
    uid = ds["datasources"][0]["uid"]
    assert dash["uid"] == "escalation-service"
    ids, cells = set(), set()
    for p in dash["panels"]:
        assert p["id"] not in ids
        ids.add(p["id"])
        g = p["gridPos"]
        assert g["x"] + g["w"] <= 24
        for x in range(g["x"], g["x"] + g["w"]):
            for y in range(g["y"], g["y"] + g["h"]):
                assert (x, y) not in cells, f"panel {p['title']} overlaps"
                cells.add((x, y))
        assert p["datasource"]["uid"] == uid and p["targets"]
        assert all(t["datasource"]["uid"] == uid and t["expr"] for t in p["targets"])
    titles = {p["title"] for p in dash["panels"]}
    for needed in ("Model version", "Error rate (5xx)", "p95 latency", "Drift: PSI per feature", "Firing alerts"):
        assert needed in titles


# ---------------------------------------------------------------- dispatcher
FIRING = {"status": "firing", "alerts": [
    {"status": "firing", "labels": {"alertname": "DriftDetected", "action": "retrain"},
     "annotations": {"summary": "drift"}, "startsAt": "2026-12-08T10:00:00Z"},
    {"status": "firing", "labels": {"alertname": "HighLatencyP95"}},
    {"status": "resolved", "labels": {"alertname": "DriftDetected", "action": "retrain"}},
]}


def test_only_firing_retrain_alerts_count():
    got = dispatcher.retrain_alerts(FIRING)
    assert len(got) == 1 and got[0]["labels"]["alertname"] == "DriftDetected"
    assert dispatcher.retrain_alerts({"alerts": "nope"}) == [] and dispatcher.retrain_alerts([]) == []


def test_dispatch_body():
    body = dispatcher.dispatch_body(dispatcher.retrain_alerts(FIRING))
    assert body["event_type"] == "drift-alert"
    assert body["client_payload"]["alertname"] == "DriftDetected" and body["client_payload"]["n_alerts"] == 1


def test_dispatch_then_cooldown():
    sent, now = [], [1000.0]
    d = dispatcher.Dispatcher("o/r", "tok", 3600, sender=lambda r, t, b: sent.append((r, t, b)) or 204,
                              clock=lambda: now[0])
    assert d.handle({"alerts": []})["action"] == "ignored"
    assert d.handle(FIRING)["action"] == "dispatched"
    now[0] += 60
    assert d.handle(FIRING)["action"] == "cooldown"
    now[0] += 3600
    assert d.handle(FIRING)["action"] == "dispatched"
    assert len(sent) == 2 and sent[0][:2] == ("o/r", "tok")


def test_failed_dispatch_is_retried_next_time():
    codes = iter([401, 204])
    d = dispatcher.Dispatcher("o/r", "tok", 3600, sender=lambda *a: next(codes))
    assert d.handle(FIRING) == {"action": "error", "status": 401}
    assert d.handle(FIRING)["action"] == "dispatched"


def test_dry_run_without_token():
    d = dispatcher.Dispatcher("o/r", "", 3600, sender=lambda *a: pytest.fail("must not send"))
    r = d.handle(FIRING)
    assert r["action"] == "dry_run" and r["would_send"]["event_type"] == "drift-alert"


def test_send_builds_the_github_request(monkeypatch):
    seen = {}

    class Resp:
        status = 204
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout):
        seen.update(url=req.full_url, method=req.get_method(), auth=req.get_header("Authorization"),
                    body=json.loads(req.data))
        return Resp()

    monkeypatch.setattr(dispatcher.urllib.request, "urlopen", fake_urlopen)
    assert dispatcher.send("o/r", "tok", {"event_type": "drift-alert"}) == 204
    assert seen == {"url": "https://api.github.com/repos/o/r/dispatches", "method": "POST",
                    "auth": "Bearer tok", "body": {"event_type": "drift-alert"}}


def test_http_endpoints():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    d = dispatcher.Dispatcher("o/r", "", 3600)
    server = ThreadingHTTPServer(("127.0.0.1", port), dispatcher.make_handler(d))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert r.status == 200
        req = urllib.request.Request(f"{base}/alert", data=json.dumps(FIRING).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert json.loads(r.read())["action"] == "dry_run"
        bad = urllib.request.Request(f"{base}/alert", data=b"{not json", method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=5)
        assert e.value.code == 400
    finally:
        server.shutdown()


def test_dashboard_json_is_generated_from_the_script(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "d.json"
    subprocess.run([sys.executable, str(MON / "grafana" / "make_dashboard.py"), str(out)], check=True,
                   capture_output=True)
    assert out.read_text(encoding="utf-8") == (MON / "grafana" / "dashboards" / "escalation.json").read_text(encoding="utf-8")
