"""Generates grafana/dashboards/escalation.json (provisioned into Grafana). Owner: B.

    python monitoring/grafana/make_dashboard.py monitoring/grafana/dashboards/escalation.json

Edit panels here, regenerate, commit both; tests/test_monitoring.py checks they match.
"""
import json, sys
DS = {"type": "prometheus", "uid": "prometheus"}
pid = 0
def target(expr, legend="", instant=False, ref="A"):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}
    if instant: t.update(instant=True, range=False)
    return t
def panel(title, ptype, x, y, w, h, targets, desc="", unit=None, thresholds=None, extra=None, options=None, custom=None):
    global pid; pid += 1
    fc = {"defaults": {}, "overrides": []}
    if unit: fc["defaults"]["unit"] = unit
    if thresholds is not None:
        fc["defaults"]["thresholds"] = {"mode": "absolute", "steps": thresholds}
    if custom: fc["defaults"]["custom"] = custom
    p = {"id": pid, "type": ptype, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets, "fieldConfig": fc, "options": options or {}}
    if extra: p.update(extra)
    return p
G, R, O = "green", "red", "orange"
def steps(*pairs): return [{"color": c, "value": v} for c, v in pairs]
stat_opts = lambda text="auto": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                                 "colorMode": "background", "graphMode": "none", "textMode": text, "justifyMode": "center"}
TS = lambda: {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi", "sort": "desc"}}
ri = "$__rate_interval"
REQ = f'sum(rate(app_requests_total{{route!="/metrics"}}[{ri}]))'
panels = [
 panel("Model version", "stat", 0, 0, 4, 4, [target("app_model_version_info", "v{{version}}", True)],
       "Champion version the service is running (Redis key `champion`).", options=stat_opts("name"),
       thresholds=steps(("blue", None))),
 panel("Requests / min", "stat", 4, 0, 4, 4, [target(f"{REQ} * 60", "", True)],
       "All routes except /metrics.", unit="short", options=stat_opts(), thresholds=steps(("blue", None))),
 panel("Error rate (5xx)", "stat", 8, 0, 4, 4,
       [target(f'sum(rate(app_requests_total{{status=~"5.."}}[{ri}])) / clamp_min(sum(rate(app_requests_total[{ri}])), 1e-9)', "", True)],
       "Alert above 5% for 2 minutes.", unit="percentunit", options=stat_opts(), thresholds=steps((G, None), (O, 0.02), (R, 0.05))),
 panel("p95 latency", "stat", 12, 0, 4, 4,
       [target(f'histogram_quantile(0.95, sum by (le) (rate(app_request_latency_seconds_bucket{{route!="/metrics"}}[{ri}])))', "", True)],
       "Alert above 1.5 s for 2 minutes.", unit="s", options=stat_opts(), thresholds=steps((G, None), (O, 1.0), (R, 1.5))),
 panel("Escalation share", "stat", 16, 0, 4, 4,
       [target(f'sum(rate(app_predictions_total{{label="escalate"}}[{ri}])) / clamp_min(sum(rate(app_predictions_total[{ri}])), 1e-9)', "", True)],
       "Share of predictions sent to a human. The reference rate is about 0.26; drift alerts on a 10-point shift.",
       unit="percentunit", options=stat_opts(), thresholds=steps(("blue", None))),
 panel("Drift alert", "stat", 20, 0, 4, 4, [target("max(app_drift_alert)", "", True)],
       "1 when at least 2 features have PSI > 0.2 or the escalation rate moved by more than 10 points (last 200 requests).",
       options=stat_opts(), thresholds=steps((G, None), (R, 1)),
       extra={"fieldConfig": {"defaults": {"thresholds": {"mode": "absolute", "steps": steps((G, None), (R, 1))},
              "mappings": [{"type": "value", "options": {"0": {"text": "OK"}, "1": {"text": "DRIFT"}}}],
              "noValue": "no reference"}, "overrides": []}}),
 panel("Requests by route and status", "timeseries", 0, 4, 12, 8,
       [target(f'sum by (route, status) (rate(app_requests_total{{route!="/metrics"}}[{ri}])) * 60', "{{route}} {{status}}")],
       "Requests per minute.", unit="short", options=TS()),
 panel("Latency quantiles", "timeseries", 12, 4, 12, 8,
       [target(f'histogram_quantile({q}, sum by (le) (rate(app_request_latency_seconds_bucket{{route!="/metrics"}}[{ri}])))', f"p{int(q*100)}", ref=r)
        for q, r in ((0.5, "A"), (0.95, "B"), (0.99, "C"))],
       "From the Redis-backed histogram (buckets 0.05 to 5 s).", unit="s", options=TS(),
       thresholds=steps((G, None), (R, 1.5)), custom={"thresholdsStyle": {"mode": "line"}}),
 panel("Predictions", "timeseries", 0, 12, 12, 8,
       [target(f"sum by (label) (rate(app_predictions_total[{ri}])) * 60", "{{label}}")],
       "Decisions per minute: escalate vs keep.", unit="short", options=TS(), custom={"stacking": {"mode": "normal"}, "fillOpacity": 30}),
 panel("Drift: PSI per feature", "timeseries", 12, 12, 12, 8, [target("app_drift_psi", "{{feature}}")],
       "Population stability index of the last 200 requests against the training reference. Above 0.2 (red line) counts as drifted.",
       options=TS(), thresholds=steps((G, None), (R, 0.2)), custom={"thresholdsStyle": {"mode": "line"}}),
 panel("LLM replies", "timeseries", 0, 20, 8, 7,
       [target(f"sum by (result) (increase(app_llm_replies_total[{ri}]))", "{{result}}")],
       "ok = OpenAI wording used; anything else = template fallback and why.", unit="short", options=TS(),
       custom={"stacking": {"mode": "normal"}, "fillOpacity": 30, "drawStyle": "bars"}),
 panel("Tool calls (simulated)", "timeseries", 8, 20, 8, 7,
       [target(f"sum by (name) (increase(app_tool_calls_total[{ri}]))", "{{name}}")], unit="short", options=TS(),
       custom={"stacking": {"mode": "normal"}, "fillOpacity": 30, "drawStyle": "bars"}),
 panel("Firing alerts", "table", 16, 20, 8, 7, [target('ALERTS{alertstate="firing"}', "", True)],
       "Rules in monitoring/prometheus/alerts.yml.",
       extra={"transformations": [{"id": "labelsToFields", "options": {}},
                                  {"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True, "__name__": True, "alertstate": True}}}]},
       options={"showHeader": True}),
]
dash = {"uid": "escalation-service", "title": "Escalation service", "tags": ["mlops", "escalation"],
        "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": False, "graphTooltip": 1,
        "refresh": "30s", "time": {"from": "now-1h", "to": "now"}, "templating": {"list": []},
        "annotations": {"list": []}, "panels": panels}
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(json.dumps(dash, indent=2) + "\n")
print(len(panels), "panels")
