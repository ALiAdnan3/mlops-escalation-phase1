# MLOps in Practice: A Learning Guide

Built around the escalation project. Every concept points to the file where it lives, so you can read
the idea here and then the real code there.

**How to read this guide.** Each topic answers four questions: *what is it*, *why does industry do it*,
*where is it in this repo*, and *what goes wrong* (the pitfall that taught people to do it). Parts A to H
follow a model's life: data → training → registry → serving → reliability → observability → closed loop →
delivery. Part K covers the LLM agent, its evals and GPUs; Part L the working process. Part I lists
exercises; Part J is a glossary.

---

## 0. The system on one page

```
                       ┌──────────── DVC pipeline (reproducible, versioned) ────────────┐
 Bitext dataset ──► ingest ─► validate ─► split ─► build_kb ─► baseline ─► train ─► evaluate ─► register
                                                                                        │ gate  │
                                                                                        ▼       ▼
                                                                         MLflow registry: escalation-model
                                                                         aliases: champion / previous / challenger
                                                                                        │ follows alias
 user ──► Caddy (TLS) ──► FastAPI API ──────────────────────────────────────────────────┘
          rate limit · API key · load shedding · security headers · shadow scoring
             │ metrics            │ JSON logs            │ traces (OTLP)       │ prediction log
             ▼                    ▼                      ▼                     ▼
        Prometheus ◄─────── Grafana ──────► Loki    Alloy ─► Tempo        trainer: Evidently drift
             │ DriftDetected / SLO burn alerts                                    │ every 60 s
             ▼                                                                    ▼
        Alertmanager ──webhook──► trainer ──REST──► Airflow DAG escalation_retrain
                                     check → train challenger → gate → promote/keep → verify → rollback
```

| Package | Responsibility |
| --- | --- |
| `src/data/` | get, validate, label and split the data; build the knowledge base (KB) |
| `src/training/` | features, model, baseline, training sweep, evaluation gate |
| `src/registry/` | register versions, champion/challenger policy, rollback |
| `src/serving/` | the online API: protection, shadow, model store, LLM writer, UI |
| `src/monitoring/` | drift detection and the drift simulator |
| `src/retraining/` | retrain a challenger; the trainer service that runs the loop |
| `src/common/` | shared: MLflow helpers, JSON logs, retries/circuit breaker, tracing |

Organising code **by lifecycle stage** (not by person or by file type) means a new engineer finds code by
asking "which stage am I in?" (decision D44).

---

## Part A: Reproducible ML

### A1. Pipelines as code (DVC)
**What.** `dvc.yaml` declares each stage's command, inputs (`deps`), parameters (`params`) and outputs
(`outs`). `dvc.lock` records the hash of every input and output of the last run. `dvc repro` re-runs only
the stages whose inputs changed.

**Why.** Notebooks and ad-hoc scripts can't answer "which data and code produced this model?". A pipeline
makes the answer a file in git, and caching makes re-runs cheap.

**Here.** `dvc.yaml` (8 stages), `params.yaml`, `dvc.lock`; `make reproduce` runs everything from scratch and
`scripts/reproduce_check.py` compares the new metrics with the committed ones (tolerance 1e-3).

**Pitfall.** A file the stage reads but doesn't declare as a dep: DVC thinks nothing changed and serves a
stale result. (Known example here: the production benchmark isn't a dep of `evaluate`, so CI forces it.)

### A2. Pinning everything
**What.** Exact versions for Python packages (`requirements.lock`, compiled with `uv`), container images
(`grafana/tempo:2.10.10`, never `latest`), and the embedding model (a Hugging Face commit hash).

**Why.** "Works on my machine" is usually an unpinned dependency. Pinning the model *revision* matters as
much as pinning code: a re-uploaded model changes every embedding.

**Here.** `requirements.lock`, `requirements-serve.txt` (slim runtime deps), `params.yaml → features.embedders[].revision`.

**Pitfall.** Pinning direct dependencies but not transitive ones; the lock file fixes both.

### A3. Data validation (data contracts)
**What.** Before training, assert what the data must look like: schema, types, allowed values, minimum
rows per class, no empty text. Fail the pipeline loudly when it doesn't.

**Why.** Most ML incidents are data incidents. A silent upstream change (new intent, empty column) trains a
worse model that still "succeeds".

**Here.** `src/data/validate.py` (Pandera), `configs/schema.yaml`; new labelled batches are validated again in
`src/retraining/retrain.py → validate_batch`.

### A4. Leak-free splits
**What.** Split so that nothing about a test example is visible during training. Near-duplicate queries
are grouped and the whole group goes to one split.

**Why.** Leakage gives great offline numbers that vanish in production, which is the most expensive kind of
wrong.

**Here.** `src/data/split.py` (group-aware), `tests/test_split.py`; the KB is built from *train rows only*
(`src/data/kb.py`).

### A5. Baselines and honest evaluation
**What.** A simple model (BM25 here) scored by the same metric code as the real one; hyper-parameters and
the decision threshold chosen on validation; the test set scored **once**.

**Why.** Without a baseline you can't tell whether ML helps. Tuning on test is leakage by another name.

**Here.** `src/training/baseline.py`, `src/training/metrics.py`, `src/training/train.py` (sweep + threshold on
val), `src/training/evaluate.py`.

### A6. Experiment tracking
**What.** Every training run logs parameters, metrics, artifacts and tags (data version, git SHA) to a
tracking server.

**Why.** Comparing 16 runs from memory is impossible; a tracker makes "why did we pick this one?"
answerable months later.

**Here.** MLflow; helpers in `src/common/tracking.py` (`data_version`, `git_sha`, `setup_mlflow`). Locally
`sqlite:///mlflow.db`; in compose the `mlflow` service.

---

## Part B: Model registry and release policy

### B1. Versions and aliases
**What.** The registry stores immutable versions of a model. *Aliases* are movable pointers:
`champion` (serving), `previous` (rollback target), `challenger` (registered but not serving). MLflow
deprecated "stages" in favour of aliases.

**Why.** Deploying = moving a pointer. Rollback = moving it back. No rebuild, no redeploy.

**Here.** `src/registry/promote.py` (`promote`, `rollback`, `status`), `src/registry/register.py`.

### B2. Evaluation gates
**What.** Automated rules a new model must pass before release. Here: not worse than the production
benchmark on the *same* fixed test set (checked by md5), and, for retrained models, no clean-test metric
drops more than 0.005 *and* F1 on the shifted set strictly improves.

**Why.** Humans approving "looks good" doesn't scale and lets regressions through.

**Here.** `src/training/evaluate.py → run_gate` (CI), `src/registry/promote.py → decide`,
`src/retraining/retrain.py → gate`.

**Pitfall.** Comparing models scored on different test sets: the comparison is meaningless. That's why
the version carries a `testset_md5` tag.

### B3. Lineage tags
Every version carries `data_version`, `testset_md5`, `git_sha`, `run_id`, and the labelled `batches` it was
trained on. Questions like "which data trained the model that made this decision?" become a lookup.

---

## Part C: Serving

### C1. API design
**What.** Versioned routes (`/v1/...`), request/response schemas (pydantic) that FastAPI turns into OpenAPI
docs, input bounds (`max_length=500`), and a request id on every response (`x-request-id`).

**Why.** Versioned routes let you change the contract without breaking clients; schemas reject bad input
before the model sees it.

**Here.** `src/serving/main.py`; docs at `/docs`.

### C2. Liveness vs readiness
`/healthz` = the process is up (restart me if not). `/readyz` = I can serve (model loaded); send no traffic
until then. Kubernetes and Docker health checks use both (`Dockerfile`, `deploy/k8s/`).

### C3. Hot-swapping models without downtime
**What.** The API polls the registry alias every 30 s. When it moves, the new version is downloaded and
loaded *beside* the old one, then swapped in with a single reference assignment.

**Why.** Requests in flight finish on the old model, new ones get the new model: no restart, no dropped
requests.

**Here.** `src/serving/model_store.py` (`refresh`, `_swap`); `/admin/reload` triggers it at once.

### C4. Explainability
Word occlusion: remove each word, re-score, report the change. It is model-agnostic and readable by
non-experts (SHAP over 384 embedding dimensions is not). `src/training/model.py → explain`.

### C5. Graceful degradation
The optional LLM only rephrases KB answers. If it is off, slow, failing or its circuit is open, the API
returns the top KB answer ("extractive") instead of an error. `src/serving/llm.py`.

### C6. Configuration (12-factor)
All settings come from environment variables with safe defaults (`src/serving/settings.py`,
pydantic-settings). The same image runs on a laptop, in compose and in the cloud; secrets never live in
the image or in git (`.env.example`, required in `deploy/compose/docker-compose.prod.yml`).

### C7. Shadow deployment
**What.** A second model (the `challenger`) scores every live request *after* the response is sent. Only
the comparison is recorded (agree/disagree, probability difference); users always get the champion.

**Why.** The offline gate uses a fixed test set; shadowing shows behaviour on today's traffic with zero
user risk. The usual next steps are a canary (a few % of real traffic) and then a full rollout.

**Here.** `src/serving/shadow.py`, `SHADOW_MODEL_URI`, alert `ShadowDisagreementHigh`.

**Related patterns.** *Canary*: route a small share of users to the new model and watch error/latency.
*Blue-green*: two full environments, switch traffic at once. *A/B test*: split traffic to measure a
business metric with statistics.

---

## Part D: Reliability patterns

### D1. Timeouts
Every network call has a timeout (LLM 20 s, registry reload 120 s, Airflow 15 s). Without one, a hung
dependency holds a worker forever and the service slowly stops answering.

### D2. Retries with exponential backoff and jitter
**What.** Retry a failed call, waiting longer each time (exponential), with randomness (jitter).
"Full jitter" waits a random time between 0 and the exponential cap.

**Why.** Many failures are transient (a restart, a blip). Without backoff, retries hammer a struggling
service; without jitter, thousands of clients retry at the same instant (*thundering herd*).

**Rules.** Retry only *transient* errors (timeouts, connection errors, 429, 502/503/504), never a 400 or
404. Honour `Retry-After`. Keep `attempts × max wait` below the caller's own deadline. Only retry
*idempotent* operations, or make them idempotent.

**Here.** `src/common/resilience.py → retrying` (tenacity), used in `src/serving/llm.py`,
`src/serving/model_store.py`, `src/retraining/service.py`, `src/monitoring/drift.py`. Airflow tasks use
`retry_exponential_backoff` (`deploy/airflow/dags/escalation_retrain.py`). Tests: `tests/test_resilience.py`.

### D3. Circuit breaker
**What.** A switch in front of a dependency. *Closed*: calls flow. After N consecutive failures it
*opens*: calls fail immediately without trying. After a cool-down it goes *half-open* and lets one trial
call through; success closes it, failure opens it again.

**Why.** Retries help with blips; a breaker helps with outages. It stops you waiting on timeouts and gives
the dependency room to recover.

**Here.** `src/common/resilience.py → CircuitBreaker`, used by the LLM writer; state exported as
`support_llm_circuit_state`; alert `LlmCircuitOpen`.

### D4. Rate limiting
**What.** Cap how many requests each client may make per time window; reply `429 Too Many Requests` with
`Retry-After` and `X-RateLimit-Limit/Remaining/Reset` headers.

**Algorithms.**
- *Fixed window*: N per calendar minute. Simple, but allows 2N across a window boundary.
- *Sliding window log*: exact, but stores every timestamp.
- *Sliding window counter* (used here): weighted mix of the current and previous window. Near-exact, cheap.
- *Token bucket*: tokens refill at a rate and each request spends one. Allows short bursts.
- *Leaky bucket*: requests drain at a fixed rate. Smooths traffic.

**Identity.** By API key when present, else by client IP. Behind a proxy, the real IP comes from
`X-Forwarded-For`, which uvicorn only trusts with `--proxy-headers`.

**Scale-out.** In-memory counters are per process; with replicas, share them in Redis
(`RATE_LIMIT_STORAGE_URI=redis://...`).

**Here.** `src/serving/protection.py` (slowapi + limits), `RATE_LIMIT`.

### D5. Load shedding (backpressure)
**What.** Cap concurrent requests; beyond the cap answer `503` + `Retry-After` immediately.

**Why.** When a server is saturated, queueing makes *every* request slow until all of them time out.
Refusing a few keeps the rest fast. This is how big services survive traffic spikes.

**Here.** `src/serving/protection.py → LoadShedder`, `MAX_INFLIGHT`; alert `RequestsBeingShed`.

### D6. Authentication and secrets
- Optional client API keys (`X-API-Key`, `API_KEYS`); admin endpoints need `ADMIN_TOKEN`.
- Compare secrets with `hmac.compare_digest` (constant time), so response timing doesn't leak how many
  characters matched.
- The public proxy blocks `/admin/*` (`deploy/cloud/Caddyfile`); all compose ports bind to `127.0.0.1`.

### D7. Browser security headers
`X-Content-Type-Options: nosniff` (no content sniffing), `X-Frame-Options: DENY` (no clickjacking),
`Referrer-Policy: no-referrer`, a Content-Security-Policy on the UI (only our own scripts), and CORS
(which other websites may call the API from a browser; empty by default). The UI escapes everything it
renders, against XSS. `src/serving/protection.py`.

### D8. Input limits
Bounded text length (pydantic), bounded body size (`413` over 16 KB) before parsing. Unbounded input is a
denial-of-service vector.

### D9. Single flight, cooldown and idempotent triggers
The trainer lets only one retrain run at a time (non-blocking lock), ignores repeated alerts for 15
minutes, and retrains only when there is a labelled batch no version has used. Alerts fire repeatedly; the
receiver must make that harmless. `src/retraining/service.py → start_retrain, unseen_batches`.

---

## Part E: Observability

### E1. The three pillars
- **Metrics**: cheap numbers over time (rates, latencies, gauges). Answer "is something wrong?"
- **Logs**: one event each, with detail. Answer "what happened to this request?"
- **Traces**: one request's path through services, as timed spans. Answer "where did the time go?"

### E2. Prometheus metrics
- *Counter*: only goes up (`support_escalation_decisions_total`); query with `rate()`.
- *Gauge*: goes up and down (`support_requests_inflight`, `support_llm_circuit_state`).
- *Histogram*: counts in buckets (`http_request_duration_seconds_bucket`); percentiles via
  `histogram_quantile()`.
- *Labels* split a metric (`{decision="escalate"}`). Never put unbounded values (user ids, request ids) in
  labels: every value is a new time series (*cardinality explosion*).
- **RED** for services: Rate, Errors, Duration. **USE** for resources: Utilisation, Saturation, Errors.
- Batch jobs push to a **Pushgateway** (the drift job), since Prometheus can't scrape a job that has ended.

**Here.** `src/serving/telemetry.py`, `deploy/compose/prometheus/prometheus.yml`.

### E3. Structured logs
One JSON object per line with fields (`request_id`, `route`, `status`, `latency_ms`, `decision`,
`model_version`, `trace_id`). Loki indexes only a few labels and stores the rest as structured metadata,
so queries stay fast and cheap. Raw customer text is *not* logged (a hash is), because logs are rarely
access-controlled like a database. `src/common/logs.py`, `deploy/compose/alloy/config.alloy`.

### E4. Distributed tracing (OpenTelemetry)
**What.** A *trace* is a tree of *spans* (name, start, duration, attributes). The trace context travels in
the W3C `traceparent` header, so the trainer's call to the API's `/admin/reload` joins the same trace.

**OpenTelemetry** is the vendor-neutral standard (SDK + OTLP protocol). Apps send to a **collector**
(Grafana Alloy here), which batches and forwards to a backend (**Tempo**). Apps know one endpoint, and
sampling or a second backend can be added in the collector without touching the apps.

**Correlation.** Every log line carries `trace_id`; in Grafana a log line links to its trace and a span
links back to its logs.

**Here.** `src/common/tracing.py` (`setup_tracing`, `span`), spans `model.predict`, `model.explain`,
`shadow.predict`; `deploy/compose/tempo/tempo.yml`; Grafana data sources in
`deploy/compose/grafana/provisioning/datasources/datasources.yml`.

### E5. SLIs, SLOs and error budgets
- **SLI** (indicator): a measured ratio, e.g. share of `/v1` requests without a 5xx.
- **SLO** (objective): the target, e.g. 99.5 % over 30 days.
- **Error budget**: what the SLO allows to fail (0.5 %). Spend it on releases and experiments; when it is
  gone, prioritise reliability.
- **Burn rate**: how fast the budget is being spent. 1 means exactly used up in 30 days; 14.4 means 2 % of
  the monthly budget in one hour.
- **Multi-window, multi-burn-rate alerts** (Google SRE Workbook): page when the burn rate is high over a
  long window (significant) *and* a short window (still happening): 14.4× over 1h and 5m, 6× over 6h and
  30m; open a ticket at 3× (1d and 2h) and 1× (3d and 6h). The alert fires fast on real outages, ignores
  blips, and resolves quickly.

**Here.** `deploy/compose/prometheus/slo.yml` (recording rules `slo:*`, alerts), tests in `slo_test.yml`,
dashboard *Reliability & SLOs*.

### E6. Alerting philosophy
Alert on symptoms users feel (SLO burn, drift, model behaviour out of band), not on every cause. Each
alert has a severity, a summary and a description. Alert rules are code: they get unit tests
(`promtool test rules`, run in CI).

### E7. ML-specific monitoring
- **Data drift**: input distribution changes (new channel, new slang). Detected here with Evidently, a
  Kolmogorov-Smirnov test per feature on a 200-prediction window vs the champion's reference
  (`src/monitoring/drift.py`). The default Wasserstein test flagged clean windows, so K-S was chosen after
  measuring.
- **Prediction drift**: output distribution changes (escalation rate outside 15-40 %, alert
  `EscalationRateOutOfBand`).
- **Concept drift**: the input→label relationship changes. It needs labels to see, hence labelled batches.
- **Shadow disagreement** (C7): challenger vs champion on live data.

---

## Part F: The closed loop and orchestration

### F1. Champion / challenger
New data → train a challenger → score both on the same fixed sets → promote only if the gate passes;
otherwise keep it as `challenger` (and shadow it). The loser stays in the registry for audit.

### F2. Retraining triggers
- *Scheduled*: every N minutes or days. Simple, but may retrain for nothing.
- *Event-driven*: retrain when monitoring says so (drift alert). Faster to react.
- Here both: Airflow runs every 15 minutes and on every `DriftDetected` alert, and the first task skips
  unless there is drift *and* new labels.

### F3. Orchestration with Airflow
**What.** A *DAG* (directed acyclic graph) of *tasks* with dependencies, a schedule, retries and a run
history. The scheduler decides what runs; an *executor* runs it (LocalExecutor here: one machine, no
Celery or Redis); the metadata DB (Postgres) remembers every run.

**Concepts in our DAG** (`deploy/airflow/dags/escalation_retrain.py`):
- `@task.short_circuit`: `check_preconditions` returns False → everything downstream is *skipped*.
- `@task.sensor(mode="reschedule")`: `wait_for_training` polls the trainer and frees its worker slot
  between pokes.
- `@task.branch`: `promoted_or_not` chooses `verify_serving` or `keep_champion`.
- `trigger_rule="one_failed"`: `rollback_if_unhealthy` runs only if verification failed.
- `max_active_runs=1`, `catchup=False`, `retries` + `retry_exponential_backoff`.
- Params: `trigger` = schedule / drift-alert / manual (sent in the run's `conf`).

**Design choice.** The DAG only calls the trainer's HTTP API, so the Airflow image needs no torch; heavy
work runs where its dependencies live. (At larger scale: `KubernetesPodOperator` runs each task in its own
container.)

**Event bridge.** Alertmanager → trainer `/alerts` → Airflow REST API (`POST /api/v2/dags/.../dagRuns`
with a JWT from `/auth/token`).

### F4. Verify after release, roll back automatically
After promotion the DAG checks that the API really serves the new version and answers a sample request.
If not, it rolls back. A release isn't done when the pointer moves; it's done when production confirms
it. Manual rollback: the `escalation_rollback` DAG, `POST /rollback`, or `python -m src.registry.promote rollback`.

---

## Part G: Delivery

### G1. Containers
Multi-stage `Dockerfile` with targets `reproduce`, `serve` and `trainer`. The serve image uses slim
runtime deps, a non-root user (uid 10001), a `HEALTHCHECK`, and offline Hugging Face mode (the model is
baked in, so start-up needs no internet). Use `.dockerignore` and pinned base images.

### G2. Compose and environments
`docker-compose.yml` is the full local system; `deploy/compose/docker-compose.prod.yml` overrides it for
the cloud VM (registry images, required secrets, Caddy for TLS); `deploy/airflow/docker-compose.airflow.yml`
is an optional layer. Same images everywhere, different config.

### G3. CI: gates in order of cost
`.github/workflows/ci.yml`: lint (ruff) → unit tests + coverage floor (55 %) → data validation → DVC
pipeline + model gate vs the production benchmark → register + reproduce check → Docker build + smoke test +
Trivy image scan; in parallel, observability config (promtool, Alloy, compose), the Airflow DAG import
check, and security scanning. Cheap checks run first, so most mistakes fail in seconds.

**Supply chain: pin what runs with your secrets.** A version tag (`@v2`, `@0.33.1`) is a movable pointer.
In March 2026 attackers force-pushed 76 of 77 tags of the popular `trivy-action` to credential-stealing
code (CVE-2026-33634); every pipeline using a tag ran it for ~12 hours. A full commit SHA can't be moved.
This repo pins third-party actions by SHA (decision D60). It was discovered the practical way: CI failed
because the old tag had been deleted during the clean-up.

### G4. CD
`deploy.yml` runs only after CI succeeded on a *push* to main (not on a fork's pull request). It builds and
pushes images to GHCR with lowercase names and SHA tags, then rolls out to the VM over SSH. Rolling back
code = redeploy the previous tag; rolling back a model = move the alias.

### G5. Dependency hygiene
Dependabot (`.github/dependabot.yml`) opens weekly PRs for pip, Docker and Actions updates; each one runs
the full CI including the model gate. Major upgrades of torch and transformers are ignored: they change the
embeddings, so they need a deliberate retrain.

### G6. Kubernetes (manifests only)
`deploy/k8s/`: Deployment (probes, resources), Service, HPA (autoscaling), PodDisruptionBudget (keep a
minimum number of replicas up during maintenance), Ingress, kustomize overlays (minikube / production).

### G7. Edge and TLS
Caddy terminates HTTPS with automatic certificates (sslip.io gives a hostname for a bare IP), proxies to
the API, and blocks `/admin/*`. Only ports 80 and 443 are public.

---

## Part H: Testing and documentation

### H1. The test pyramid for ML systems
| Level | Examples here |
| --- | --- |
| Unit | features, labels, split leakage, promotion policy, retry/breaker (`tests/`) |
| Contract | API schemas, status codes, headers (`tests/test_service.py`) |
| Data | schema/validation tests (`tests/test_validate.py`), batch validation |
| Model | evaluation gate, reproduce check, shifted-set scoring |
| Config | alert/SLO rule tests (promtool), DAG import test, compose/Alloy validation |
| Performance | Locust with an SLO gate (`tests/load/locustfile.py`, `make load-test`) |

Google's *ML Test Score* rubric (28 tests across data, model, infrastructure and monitoring) is a good
checklist for what is still missing.

**A real result from this repo.** The first load test *failed* the gate: p95 10 s. Removing shadow scoring
gave 600 ms (still failing); pinning PyTorch to one thread per request (`OMP_NUM_THREADS=1`) gave p50 49 ms
and p95 210 ms. Lessons: measure before believing, shadowing every request doubles cost (so sample it),
and with a threadpool each request should not also try to use every core (decision D54).

### H2. Coverage as a floor, not a goal
The CI floor (55 %) sits just below the current figure: it catches new untested code without encouraging
tests written only to move a number. Pipeline stages are covered end to end by `dvc repro`.

### H3. Architecture decision records
`ARCHITECTURE_AND_DECISIONS.md` records each decision (D1-D53): what was chosen, the alternatives, and why,
with sources in the research log. Future you will want the *why*.

### H4. Model card
`docs/model_card.md` (Mitchell et al.): intended use, out-of-scope use, factors, metrics, data, ethics,
caveats.

### H5. Privacy by default
Hash queries in logs (`LOG_RAW_QUERIES=false`), redact LLM traces to sizes (`_redact` in
`src/serving/llm.py`), keep secrets out of git and images, and use loopback-only ports.

---

## Part K: LLM agents, agent evals and GPUs

### K1. What an "agent" is here
**What.** An LLM in a loop with *tools*: functions it may ask the program to run (search the knowledge
base, look up an order, open a ticket). The program runs the tool and sends the result back; the LLM
then answers or asks for another tool.

**Why.** An LLM alone can only talk; tools let it act on real data and keep its answers tied to it.

**Here.** `src/agent/graph.py` (LangGraph state machine), `src/agent/tools.py` (tools + JSON schemas),
`src/serving/llm.py` (the OpenAI-compatible client).

### K2. Deterministic gate, generative answer
The decision "may the bot answer at all?" stays with the small, tested, fast ML model. The LLM only
writes answers for cases the gate let through. Escalations open a ticket *without* an LLM, so the most
important path works even when the LLM is down. Keep critical decisions in predictable code.

### K3. Tool calling (function calling)
- Each tool is described by a JSON schema (name, description, parameters). The model replies with
  `tool_calls` (name + JSON arguments) instead of text.
- The program validates and runs them and appends `role: tool` messages with the results.
- **Treat model output as untrusted input**: unknown tools and malformed arguments come back to the LLM
  as errors, never as crashes (`tools.run`); order ids are validated with a regex.

### K4. Guardrails for agent loops
- **Round cap** (`AGENT_MAX_TOOL_ROUNDS=3`): after the cap, tools are withheld and the model must answer,
  so a confused model can't loop (and spend) forever.
- **Grounding instruction**: answer only from tool results.
- **Fallback**: the extractive KB answer when the LLM is unavailable.
- **Resilience**: retries + circuit breaker (Part D).
- **Privacy**: traces record sizes and tool names, not customer text.

### K5. Why a graph framework (LangGraph)
Nodes (route, handoff, agent, tools, extractive) and edges make the flow explicit: you can draw it, test
each node, trace it in LangSmith, and add a step (a guardrail, a human-approval node) as one node and
one edge. A hand-written `while` loop works too, but its flow hides in control statements.

### K6. Evaluating agents
- **Golden set**: fixed cases with the expected *route*, expected *tools* and *facts* the answer must
  contain (`tests/evals/agent_golden.yaml`).
- **Score the path, not just the text**: route accuracy and tool selection catch failures a fluent answer
  hides.
- **Groundedness**: is each claim supported by the tool results? Here: a lexical overlap check, plus an
  optional **LLM-as-judge** with a fixed rubric. Judges agree with people only ~60-85 % and are biased
  (toward position and length), so they are a second signal, not the gate.
- **Stub vs live**: CI runs a deterministic stub LLM (no secrets, no cost, still tests routing, the
  graph and tools); live runs use the real model and track latency and tokens (cost).
- **Gate**: thresholds in the YAML; the run exits non-zero below them, like the model gate.

**Here.** `scripts/run_agent_evals.py`, `make agent-evals`, CI step "Agent eval gate".

### K7. Choosing an LLM
- Start with the cheapest model that supports tool calling (here `gpt-5-nano`, $0.05 / $0.40 per
  million tokens), measure with the eval set, and move up only if the evals demand it.
- Reasoning models take `max_completion_tokens` and reject a custom temperature; the client adapts
  (`request_body`).
- Track tokens: `support_llm_tokens_total`.
- Allowed parameters differ *per model*, not just per provider. Here `gpt-6-luna` (and `gpt-5.6-luna`) rejects
  `reasoning_effort=minimal`, and on Chat Completions it rejects tools plus any reasoning effort, so
  the project runs it with `none` (D61). The first live eval caught this: every call failed, the agent
  fell back to KB answers, and tool selection read 0.0. Always re-run the eval set after switching models.

### K8. GPU vs CPU, and reproducibility
- On the laptop GPU, embedding runs 12x faster (2,380 vs 199 texts/s), with vectors differing by at
  most 3.6e-7.
- Different hardware gives slightly different floats, so the committed results stay CPU-based
  (`EMBED_DEVICE=cpu`), GPU results get a separate cache key, and the GPU is used for experiments and
  retraining.
- Rule: fix the hardware *and* the software when you claim reproducibility.

**Here.** `src/training/features.py → resolve_device`, `scripts/benchmark_embeddings.py`.

### K9. Data and registry safety
- New labelled data is versioned (DVC hash in git, `make version-batches`), so "which data trained v5"
  is answerable and restorable.
- The registry is backed up (`make backup`), because rollback depends on its aliases.

---

## Part L: How the work was done

The guide above explains *what* each practice is. `docs/process/how_this_project_was_built.md` shows
*how the work moved*:
- the loop every change went through: understand → plan + research → small change → test → review →
  verify for real → record → commit;
- the 14 phases in order, with what broke in each and the lesson;
- a from-scratch reproduce runbook.

Read it next to `git log`: each phase maps to a handful of commits.

---

## Part I: Exercises (learn by breaking things)

1. **Rate limit**: `RATE_LIMIT=5/minute`, send 6 requests; read the `429` headers. Switch the storage to
   Redis with two API replicas and see the limit shared.
2. **Circuit breaker**: enable the LLM with a wrong `LLM_BASE_URL`; watch `support_llm_circuit_state` go
   0 → 2, then fix the URL and watch half-open → closed.
3. **Load shedding**: `MAX_INFLIGHT=2`, run `make load-test`; find the 503s on the Reliability dashboard.
4. **Tracing**: send a chat request, copy `trace_id` from the API log in Grafana → Explore → Loki, and open
   the trace in Tempo.
5. **SLO burn**: in `slo_test.yml`, change the error rate until the page stops firing; work out the
   threshold from 14.4 × 0.5 %.
6. **Drift loop**: follow `docs/demo.md`: shifted traffic → `DriftDetected` → Airflow run → v(N+1) promoted
   → rollback.
7. **Shadow**: register a deliberately bad challenger and watch `ShadowDisagreementHigh`.
8. **Reproducibility**: change one value in `params.yaml`, run `dvc status` and `dvc repro`; see which stages
   re-run and why.
9. **Agent**: run `make agent-evals`, then make the system prompt vaguer and watch tool selection and
   groundedness drop. Lower `AGENT_MAX_TOOL_ROUNDS` to 1 and see which cases fail.
10. **GPU**: run `scripts/benchmark_embeddings.py` on CPU and GPU; explain the difference in the last digits.

---

## Part J: Glossary

| Term | Meaning |
| --- | --- |
| Alias | movable pointer to a registry version (champion, previous, challenger) |
| Backoff / jitter | growing / randomised wait between retries |
| Burn rate | error-budget spend speed; 1 = budget lasts the SLO window exactly |
| Canary | release to a small share of traffic first |
| Cardinality | number of distinct label combinations, i.e. time series |
| Circuit breaker | stops calling a failing dependency for a while |
| Collector | middle tier that receives, processes and exports telemetry (Alloy) |
| DAG | Airflow workflow: tasks + dependencies, no cycles |
| Data drift | change in the input distribution |
| Error budget | allowed failure under an SLO |
| Idempotent | safe to repeat with the same effect |
| K-S test | two-sample test comparing distributions (drift) |
| Load shedding | refusing work when saturated to protect latency |
| OTLP | OpenTelemetry protocol for sending traces, metrics and logs |
| Pushgateway | lets short-lived jobs push metrics to Prometheus |
| Readiness | "can serve traffic now" (vs liveness: "process alive") |
| Shadow deployment | score live traffic with a candidate without serving it |
| SLI / SLO | measured indicator / target for it |
| Span / trace | timed operation / tree of spans for one request |
| Thundering herd | many clients retrying at the same moment |
| Tool calling | the LLM returns a structured request to run a named function with JSON arguments |
| Golden set | fixed evaluation cases with expected outcomes, re-run on every change |
| LLM-as-judge | using an LLM with a rubric to grade another LLM's output |
| Groundedness | an answer's claims are supported by the provided evidence |

---

*Generated from `docs/learning/mlops_learning_guide.md`; rebuild the PDF with
`python docs/learning/build_pdf.py`.*
