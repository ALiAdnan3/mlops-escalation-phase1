# Contracts between B and C (draft v1, sign off by reply or PR approval)
 
Purpose: each side can build and test its part alone, against these shapes, with stubs for the other side.
Change a contract only by a PR that both approve. Everything here is JSON over HTTP or Python signatures.
 
## 1. Who edits which files (no overlap, so no merge conflicts)
 
| C owns | B owns |
| --- | --- |
| `src/**` (modeling, features, gate, retrain, promote, model) | `serving/reply.py`, `serving/tools.py`, `serving/telemetry.py` |
| `serving/app.py`, `serving/head.py`, `serving/onnx_encoder.py`, `serving/drift.py` | `serving/assets/mock_orders.json`, `prompts/**`, `src/prompt_gate.py` |
| `scripts/export_onnx.py`, `scripts/simulate_drift.py`, `scripts/check_parity.py` | `public/**` (UI), `monitoring/**`, `vercel.json`, `Dockerfile.serve` |
| `benchmarks/**`, `params.yaml`, `dvc.yaml`, `reports/**`, `data/drift/**` | `.github/workflows/**`, `scripts/simulate_traffic.py`, `scripts/canary.py`, `src/rollback.py` |
| tests for the files above | tests for the files above |
 
Shared, edited by small PRs the other reviews: `serving/requirements.txt`, `README.md`, `docs/contracts.md`.
Rule: one branch per package, PR into `main`, the other person approves. Nobody pushes to `main`.
 
## 2. HTTP API (served by C's `serving/app.py`, consumed by B's UI, canary and traffic replay)
 
Errors: bad input -> `422 {"detail": ...}`; rate limited -> `429` (reserved: no API rate limit is implemented yet); head not loaded -> `503 {"detail":"model not ready"}`.
Never `500` for malformed input. `query`: string, 1 to 500 characters.
 
`POST /predict` `{"query": str}` ->
```json
{"request_id": "uuid", "query": "...", "escalate": true, "probability": 0.93, "threshold": 0.37,
 "intent": "complaint", "intent_confidence": 0.81,
 "matches": [{"kb_id": "kb123", "intent": "complaint", "text": "...", "score": 0.81}],
 "model": {"version": "4", "data_version": "fe396e512f33"}, "latency_ms": 41.2}
```
`matches` has the top 3 KB entries by cosine. `intent` = intent of the top-1 match; `intent_confidence` = its cosine.
 
`POST /reply` `{"query": str, "fields": {"order_number": "A123"}}` (`fields` optional) ->
```json
{"request_id": "uuid", "prediction": {"...the /predict object without request_id..."},
 "reply": "...", "reply_path": "template", "fallback_reason": null,
 "tool": {"name": "get_order_status", "args": {"order_number": "A123"}, "result": {"status": "shipped"}, "simulated": true},
 "ticket_id": null, "latency_ms": 55.0}
```
`reply_path` is `"template"` or `"llm"`; `fallback_reason` is null or one of `llm_disabled`, `timeout`, `error`,
`empty`, `placeholder_leak`, `daily_cap`, `rate_cap`. `tool` is null when escalated or no tool maps to the intent;
`ticket_id` is set only when `prediction.escalate` is true.
 
`POST /explain` `{"query": str}` ->
`{"method": "occlusion", "base_probability": 0.93, "tokens": [{"text": "refund", "delta": -0.31}], "latency_ms": 180.0}`
(`delta` = probability with the token removed minus base; negative means the token supported escalation.)
 
`POST /feedback` `{"request_id": str, "query": str, "predicted_escalate": bool, "correct_escalate": bool, "comment": str|null}` -> `{"ok": true}`
 
`GET /health` -> `{"status": "ok"|"degraded", "model": {"version": "4", "data_version": "..."}, "head_loaded_at": "iso",
"redis": true, "llm": {"enabled": true, "calls_today": 12}}`
 
`GET /metrics` (header `Authorization: Bearer $METRICS_TOKEN`) -> Prometheus text, rendered by B's `telemetry.render_prometheus`.
 
`GET /drift` -> output of `serving.drift.compute_drift` (section 5).
 
## 3. Redis keys (Upstash, REST client)
 
| Key | Type | Content |
| --- | --- | --- |
| `champion` | string (JSON) | `{"version":"4","run_id":"...","artifact_uri":"models:/escalation-model/4","updated_at":"iso"}`, written by promote and rollback |
| `metrics` | hash | fields below |
| `window` | list | newest first, `LPUSH` + `LTRIM 0 199`; each item a JSON row (section 5) |
| `feedback` | list | JSON rows from `/feedback` |
| `llm_calls:<YYYY-MM-DD>` | int | daily OpenAI call counter, TTL 2 days |
| `rl:<ip>:<minute>` | int | reserved for a per-IP API rate limit, not implemented |
| `llm_rl:<ip>:<YYYYMMDDHHMM>` | int | per-IP LLM call counter for `/reply` (cap `LLM_PER_IP_PER_MIN`), TTL 120 s; written by B's `reply.py`, separate from `rl:` so it never double-counts the API rate limit |
 
`metrics` hash fields: `req:<route>:<status>`; `lat:<route>:<le>` (cumulative buckets, `le` in
0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, +Inf) and `lat_sum:<route>`; `pred:escalate`, `pred:keep`; `err:<type>`;
`tool:<name>`; `llm:ok`, `llm:fallback:<reason>`. Budget: at most 6 Redis commands per request.
 
## 4. Python interfaces (stubs are committed first, real code replaces them)
 
B, `serving/telemetry.py`:
```python
def record_request(redis, route: str, status: int, latency_s: float,
                   row: dict | None = None, prediction: dict | None = None) -> None: ...
def render_prometheus(redis) -> str: ...
```
`row` is the drift row (section 5) and is pushed to `window` when given.
 
B, `serving/reply.py` and `serving/tools.py`:
```python
def build_reply(prediction: dict, fields: dict, tool: dict | None, redis, llm=None) -> dict:
    """-> {"reply": str, "reply_path": "template"|"llm", "fallback_reason": str|None}. Never raises."""
def run_tool(intent: str, escalate: bool, fields: dict) -> dict | None: ...
def create_ticket(redis, prediction: dict) -> str: ...
```
Per-IP LLM cap: `serving.reply.CLIENT_IP` is a `contextvars.ContextVar[str | None]`. The app sets it once per
request (`reply.CLIENT_IP.set(client_ip)`); while it is unset, only the daily cap applies.
C, `serving/head.py`:
```python
def load_head(redis, mlflow_client=None) -> "Head":   # reads `champion`, downloads the artifact to /tmp if the version changed
class Head:
    version: str; data_version: str; threshold: float
    def score(self, emb: np.ndarray, query: str) -> dict: ...   # /predict fields (without latency); length features need the query
    def score_batch(self, queries: list[str], embs: np.ndarray) -> list[dict]: ...   # used by /explain
```
C, `serving/drift.py`: see section 5.
 
## 5. Drift row and reference profile
 
Row (one per request, produced by C's app, stored by B's telemetry):
`{"ts": 1733600000, "qlen_tokens": 9, "qlen_chars": 48, "top1": 0.81, "gap12": 0.07, "probability": 0.93, "escalate": 1}`
 
Reference profile JSON (`serving/assets/reference.json`, committed to git; built by `scripts/build_reference.py`, C,
from the val split through the serving ONNX encoder; rebuild when the encoder or champion head changes):
`{"version": 1, "n": 4035, "escalation_rate": 0.26, "features": {"qlen_tokens": {"edges": [..], "ref_frac": [..]}, "top1": {...}, "gap12": {...}, "probability": {...}, "qlen_chars": {...}}}`
 
```python
def compute_drift(reference: dict, rows: list[dict], psi_alert=0.2, min_features=2, rate_shift=0.10) -> dict:
    """-> {"window_size": int, "features": {name: {"psi": float, "ks_p": float, "drifted": bool}},
           "escalation_rate": {"reference": float, "current": float, "shift": float},
           "alert": bool, "checked_at": "iso"}"""
```
Fewer than 50 rows -> `alert: false`, `window_size` shown.
 
## 6. CLI contracts
 
- `python -m src.gate --candidate <head.joblib> --benchmark benchmarks/production.json --out reports/gate.json`
  exit 0 pass, 1 fail, 2 error. (C) B's `ci.yml` calls exactly this.
- `python -m src.retrain --batch data/drift/feedback_train.parquet --out reports/retrain.json` (C) registers alias `challenger`. Threshold is tuned on `feedback_val.parquet` next to
  the batch (`--tune` to override); `--dry-run` registers nothing; exit 2 on error.
- `python -m src.promote --out reports/promotion.json` (C) exit 0 promoted, 1 rejected (not an error), 2 error. Promotes only
  if clean-test F1 drops at most 0.005, clean recall_R2 at most 0.01 and drifted-test F1 gains at least 0.01 (params `promote`).
  A rejected challenger is archived and tagged `rejected`. It refuses to run if Redis `champion` and the registry alias
  name different versions. `--dry-run` changes nothing.
- `python -m src.weak_model --out reports/weak_model.json` (C) registers the broken version for the rollback drill (tagged
  `rejected`, no alias); pass its version as `drill_bad_version`. The service re-reads Redis `champion` every 5 s
  (`HEAD_REFRESH_S`; keep it below the 10 s that `retrain.yml` waits before the canary).
- `python -m src.rollback --out reports/rollback.json` (B) restores the previous version in registry + Redis `champion`.
- `python scripts/check_parity.py` (C) exit 0 pass, 1 fail, 2 inputs missing. B's CI runs it with no flags. It checks the ONNX
  encoder (int8) against the training path: cosine >= 0.999 and identical decisions >= 99.5% on all val queries, and
  test F1 / recall_R2 / PR-AUC within the tolerances of `benchmarks/production.json`. Probability differences are reported,
  not gated.
- `python scripts/canary.py --url <app> --n 100` (B) exit non-zero on error rate or decision disagreement.
 
## 7. Registry and naming
 
Model `escalation-model`; alias `champion` = production, `challenger` = candidate; stages Production / Staging /
Archived. The artifact inside a model version is the head, `model/artifacts/escalation_model.joblib`.
Prometheus metric names: `app_requests_total{route,status}`, `app_request_latency_seconds` (histogram),
`app_predictions_total{label}`, `app_errors_total{type}`, `app_tool_calls_total{name}`,
`app_llm_replies_total{result}`, `app_model_version_info{version}`, `app_drift_psi{feature}`, `app_drift_alert`.
 