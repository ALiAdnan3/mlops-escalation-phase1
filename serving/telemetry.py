"""Request metrics in Redis, rendered as Prometheus text. Owner: B.

Why Redis and not prometheus_client counters: on Vercel every request can land on a different,
short-lived instance, so in-process counters would be per instance and vanish when the instance is
frozen. All counters therefore live in ONE Redis hash, `metrics`, and `/metrics` renders the global
totals from it (docs/contracts.md section 3).

Hash fields
    req:<route>:<status>    requests                           -> app_requests_total{route,status}
    lat:<route>:<le>        requests whose latency fell in the -> app_request_latency_seconds_bucket
                            bucket with upper bound <le>          (stored per bucket, made cumulative
                                                                   when rendered: 1 write per request
                                                                   instead of up to 8)
    lat_sum:<route>         summed latency in seconds          -> app_request_latency_seconds_sum
    pred:escalate|pred:keep decisions                          -> app_predictions_total{label}
    err:<type>              errors (http_5xx here; other       -> app_errors_total{type}
                            modules may add their own types)
    tool:<name>             tool calls (written by reply.py)   -> app_tool_calls_total{name}
    llm:ok, llm:fallback:<reason>   reply outcomes (reply.py)  -> app_llm_replies_total{result}

Redis budget: record_request sends at most 6 commands, as one pipeline (one network round trip on
Upstash's REST API):
    HINCRBY req, HINCRBY lat bucket, HINCRBYFLOAT lat_sum,
    then on success (status < 500): HINCRBY pred, LPUSH window, LTRIM window
    or on failure  (status >= 500): HINCRBY err:http_5xx
"""
from __future__ import annotations

import json
import logging

log = logging.getLogger("serving.telemetry")

METRICS_KEY = "metrics"
WINDOW_KEY = "window"
WINDOW_SIZE = 200
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)   # seconds; +Inf is implicit


# ----------------------------------------------------------------------------- redis helpers
def _pipeline(redis):
    """redis-py / fakeredis: pipeline(transaction=False); upstash_redis: pipeline()."""
    try:
        return redis.pipeline(transaction=False)
    except TypeError:
        return redis.pipeline()


def _execute(pipe):
    """upstash_redis runs a pipeline with exec(); redis-py and fakeredis with execute().

    Check exec() first: upstash_redis's Pipeline also has execute(command), a different method
    (send one raw command), so calling execute() on it raises TypeError and nothing is written."""
    return pipe.exec() if hasattr(pipe, "exec") else pipe.execute()


def _text(x) -> str:
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def _le(value: float) -> str:
    """Prometheus spelling of a bucket bound: 1.0 -> '1', 0.05 -> '0.05'."""
    return "+Inf" if value == float("inf") else f"{value:g}"


def bucket_for(latency_s: float) -> str:
    """Smallest bucket bound >= latency (Prometheus buckets are 'less than or equal')."""
    for b in BUCKETS:
        if latency_s <= b:
            return _le(b)
    return "+Inf"


def count(redis, field: str, n: int = 1) -> None:
    """Add n to one counter in the metrics hash (1 command). For other modules, e.g. reply.py."""
    if redis is not None:
        redis.hincrby(METRICS_KEY, field, n)


# ----------------------------------------------------------------------------- write path
def record_request(redis, route: str, status: int, latency_s: float,
                   row: dict | None = None, prediction: dict | None = None) -> None:
    """Count one request. Called once per request by the app's middleware. At most 6 commands."""
    if redis is None:
        return
    latency_s = max(0.0, float(latency_s))
    pipe = _pipeline(redis)
    pipe.hincrby(METRICS_KEY, f"req:{route}:{int(status)}", 1)
    pipe.hincrby(METRICS_KEY, f"lat:{route}:{bucket_for(latency_s)}", 1)
    pipe.hincrbyfloat(METRICS_KEY, f"lat_sum:{route}", round(latency_s, 6))
    if status >= 500:
        pipe.hincrby(METRICS_KEY, "err:http_5xx", 1)
    else:
        if prediction is not None:
            pipe.hincrby(METRICS_KEY, "pred:escalate" if prediction.get("escalate") else "pred:keep", 1)
        if row is not None:
            pipe.lpush(WINDOW_KEY, json.dumps(row, separators=(",", ":")))
            pipe.ltrim(WINDOW_KEY, 0, WINDOW_SIZE - 1)
    _execute(pipe)


# ----------------------------------------------------------------------------- read path
def _escape(v: str) -> str:
    """Label value escaping from the Prometheus text format: backslash, double quote, newline."""
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(**kv) -> str:
    return "{" + ",".join(f'{k}="{_escape(str(v))}"' for k, v in kv.items()) + "}"


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


class _Out:
    def __init__(self):
        self.lines: list[str] = []

    def family(self, name: str, kind: str, help_text: str):
        self.lines += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]

    def sample(self, metric: str, value, /, **labels):
        self.lines.append(f"{metric}{_labels(**labels) if labels else ''} {_num(value)}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _parse(hash_: dict) -> dict:
    """Group the flat hash into metric families."""
    g = {"req": {}, "lat": {}, "lat_sum": {}, "pred": {}, "err": {}, "tool": {}, "llm": {}}
    for k, v in hash_.items():
        k, v = _text(k), float(_text(v))
        kind, _, rest = k.partition(":")
        if kind in ("req", "lat"):
            route, _, last = rest.rpartition(":")      # routes contain no ':'; status / le is last
            if route:
                g[kind][(route, last)] = v
        elif kind == "llm":
            g["llm"][rest.partition(":")[2] if rest.startswith("fallback:") else rest] = v
        elif kind in g:
            g[kind][rest] = v
    return g


def _drift_lines(redis, out: _Out) -> None:
    """Drift gauges, if C's serving.drift exposes load_reference() (agreed extension, see README)."""
    try:
        from serving import drift
        load_reference = getattr(drift, "load_reference", None)
        if load_reference is None:
            return
        rows = [json.loads(_text(x)) for x in redis.lrange(WINDOW_KEY, 0, WINDOW_SIZE - 1)]
        d = drift.compute_drift(load_reference(), rows)
    except Exception:
        log.exception("drift metrics failed")
        return
    out.family("app_drift_psi", "gauge", "Population stability index of each input/prediction feature, last 200 requests.")
    for feature, f in sorted(d.get("features", {}).items()):
        out.sample("app_drift_psi", f.get("psi", 0.0), feature=feature)
    out.family("app_drift_alert", "gauge", "1 when the drift rule fires (2+ features PSI > 0.2 or escalation rate shift > 10 points).")
    out.sample("app_drift_alert", 1 if d.get("alert") else 0)


def render_prometheus(redis) -> str:
    """Prometheus text exposition (format 0.0.4) of the global counters in Redis. Never raises."""
    out = _Out()
    out.family("app_metrics_redis_up", "gauge", "1 if the metrics store (Redis) answered this scrape.")
    if redis is None:
        out.sample("app_metrics_redis_up", 0)
        return out.text()
    try:
        g = _parse(redis.hgetall(METRICS_KEY) or {})
        champion = redis.get("champion")
    except Exception:
        log.exception("metrics read failed")
        out.sample("app_metrics_redis_up", 0)
        return out.text()
    out.sample("app_metrics_redis_up", 1)

    out.family("app_requests_total", "counter", "HTTP requests by route and status.")
    for (route, status), v in sorted(g["req"].items()):
        out.sample("app_requests_total", v, route=route, status=status)

    out.family("app_request_latency_seconds", "histogram", "Request latency in seconds.")
    routes = sorted({r for r, _ in g["lat"]} | set(g["lat_sum"]))
    for route in routes:
        running = 0.0
        for le in [_le(b) for b in BUCKETS] + ["+Inf"]:
            running += g["lat"].get((route, le), 0.0)
            out.sample("app_request_latency_seconds_bucket", running, route=route, le=le)
        out.sample("app_request_latency_seconds_sum", g["lat_sum"].get(route, 0.0), route=route)
        out.sample("app_request_latency_seconds_count", running, route=route)

    out.family("app_predictions_total", "counter", "Escalation decisions by label.")
    for label, v in sorted(g["pred"].items()):
        out.sample("app_predictions_total", v, label=label)

    out.family("app_errors_total", "counter", "Errors by type.")
    for t, v in sorted(g["err"].items()):
        out.sample("app_errors_total", v, type=t)

    out.family("app_tool_calls_total", "counter", "Mock tool calls by tool name.")
    for name, v in sorted(g["tool"].items()):
        out.sample("app_tool_calls_total", v, name=name)

    out.family("app_llm_replies_total", "counter", "Reply outcomes: ok = LLM reply used, otherwise the fallback reason.")
    for result, v in sorted(g["llm"].items()):
        out.sample("app_llm_replies_total", v, result=result)

    if champion:
        try:
            version = str(json.loads(_text(champion))["version"])
            out.family("app_model_version_info", "gauge", "Model version the service should run (Redis key champion).")
            out.sample("app_model_version_info", 1, version=version)
        except (ValueError, KeyError, TypeError):
            log.warning("champion key is not valid JSON with a version")

    _drift_lines(redis, out)
    return out.text()
