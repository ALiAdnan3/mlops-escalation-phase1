# Architecture and Decisions

Living document for the `rough-dev` branch. It records what exists, what we are building, every tool
choice and why, and progress per module. Update it at the end of every Plan -> Code -> Review loop.

- **Branch:** `rough-dev` (local only, never pushed)
- **Started:** 2026-11-30
- **Status:** Phase 1 complete and the final-brief system built (M0-M12). All local checks pass; the cloud deploy needs your account (see section 11).

---

## 1. Where the project stands

### Goal

An autonomous customer-support system: RAG answers from a knowledge base, tool calls (order/refund
lookups), and a trained model that decides when to hand the customer to a human. Final stack from the
proposal: Llama/Mistral via Ollama, Docker, CI/CD, Prometheus/Grafana.

**Phase 1** (current course deliverable, from the work-division doc) must prove the ML core is versioned,
leak-free and reproducible: DVC data + validation, leak-free splits + baseline, MLflow tracking + registry,
one-command reproduction.

### What is already built and verified (table started 2026-11-30, updated 2026-12-01)

| Stage / item | Owner | State |
| --- | --- | --- |
| `ingest` (HF, pinned revision) | A | done |
| `validate` (Pandera gate, `reports/validation.json`) | A | done |
| `split` (group-aware 70/15/15, threshold 0.85) | B | done |
| `build_kb` (train only, no R3, 50/intent, 1,200 entries) | B | done |
| `baseline` (BM25 + tau + keywords, MLflow `baseline-bm25`) | B | done. Test F1 0.463, hit@1 0.723 |
| DVC remote (DagsHub S3), `dvc.lock` | A | done |
| Tests | A, B | **40 passed** on this machine |
| `dvc status` | | **up to date** |
| `features`, `train`, `evaluate`, `register` | C | done (2026-11-30): test F1 0.981, gate, registry aliases |
| `Dockerfile`, `Makefile`, `make reproduce` | C | done |
| Serving, observability, closed loop, CI/CD | final project | done and verified live (progress log, section 9) |
| Agent (LangGraph + tools) and agent evals | final project | done 2026-12-01 (D55) |
| Cloud deployment | final project | runbook only (`deploy/cloud/`); not deployed yet |

Local tooling: Python 3.11.15 (uv venv), Docker 29.7, minikube 1.39, gh, uv. **Missing:** make,
kind/k3d, helm, kubectl (minikube bundles one), Ollama (will run as a container).

### Assumptions (no brief exists for the later phases)

1. Phase 1 scope = the work-division doc (sections 2, 6, 8). Everything after is "final project" scope
   taken from the proposal summary in that doc.
2. Frozen Day-1 decisions stay frozen: dataset, labels, seed 42, Python 3.11, tool list, stage order,
   data contracts, MLflow names.
3. No API keys are assumed (LangSmith, DagsHub write, cloud). Each integration has an env-var switch and a
   working local fallback.
4. **While on `rough-dev`, MLflow runs go to a local `sqlite:///mlflow.db`, not the team DagsHub**, so
   experiments don't clutter the shared tracking server. Switching is one env var once the work is merged.

### Final-submission brief (TA, received 2026-11-30): this drives the priorities

| Requirement | How we meet it |
| --- | --- |
| Containerized inference service on a cloud, connected to a UI; live inputs; explanations | FastAPI serves the API **and** a lightweight HTML/JS UI (one container, one URL). Explanations: escalation probability vs threshold, **word-level occlusion saliency** (drop each word, measure the probability change), top-k retrieved KB answers with similarity, and the retrieval-feature values the classifier saw |
| Eval-gated CI/CD on every PR: unit tests, data validation, model evaluation gate that blocks deployment if worse than the production benchmark on a fixed test set | `ci.yml` runs pytest, the `validate` stage (Pandera), and `evaluate`, which **fails** if the candidate is worse than `reports/registered_metrics.json` (the champion's benchmark, committed) on `test.parquet` (same data hash) or doesn't beat the baseline. The deploy workflow only runs after CI passes on main |
| Live observability: latency, errors, input/prediction drift | Prometheus + Grafana (RED metrics), Evidently drift job over the prediction log -> Pushgateway -> `DriftDetected` alert |
| Closed-loop retraining and rollback | Drift simulator feeds a shifted batch -> alert -> Alertmanager webhook -> `trainer` service retrains with the new labelled batch -> registers a **challenger** -> promotion policy compares it with the **champion** (fixed test set + new batch) -> promote (move the `champion` alias, keep `previous`) or reject; one-command rollback moves the alias back. The API reloads the model by alias without a restart |
| Live URL + 5-min demo video | Whole compose stack on one cloud VM (plan in section 3.4, D30); demo script in `docs/demo.md` |

**Re-prioritisation:** the LangGraph agent and tool-calling (D17, D18) move to *optional/after submission*.
LLM answer generation stays as a small flag-gated feature with the extractive fallback (D15, D16), since
the brief mentions "prompt versions".

---

## 2. Target architecture

```mermaid
flowchart LR
  subgraph P1["Phase 1: offline ML pipeline (DVC)"]
    HF[(Hugging Face<br/>Bitext @pinned rev)] --> ING[ingest] --> VAL[validate<br/>Pandera] --> SPL[split<br/>group-aware]
    SPL --> KB[build_kb] --> BASE[baseline<br/>BM25]
    SPL --> TR[train<br/>features + sweep]
    KB --> TR --> EV[evaluate<br/>test once + gate] --> REG[register<br/>escalation-model@champion]
  end

  REG -->|model artifact| API

  subgraph P2["Final project: online system"]
    U((customer)) --> API[FastAPI service]
    API --> GATE{escalation model}
    GATE -->|escalate| HAND[handoff: create ticket]
    GATE -->|bot answers| AG[agent: retrieve + LLM + tools]
    AG --> OLL[Ollama<br/>Llama/Mistral]
    AG --> TOOLS[tools: order/refund lookup]
    AG -.no LLM.-> EXT[extractive fallback:<br/>top KB answer]
  end

  subgraph OBS["Observability"]
    API -->|/metrics| PROM[Prometheus] --> GRAF[Grafana]
    PROM --> AM[Alertmanager]
    API -->|JSON logs| ALLOY[Grafana Alloy] --> LOKI[Loki] --> GRAF
    AG -.traces.-> LS[LangSmith<br/>optional]
    API -->|prediction log| DRIFT[Evidently drift job]
  end
```

Key idea: **the escalation decision is a deterministic, versioned ML model, not the LLM.** The LLM only
writes answers for queries the model has cleared. That keeps the risky decision reproducible and
measurable, which matches the Phase 1 note that LLM self-confidence is out of scope.

### Repo layout (after D44)

```
src/common/          tracking.py (MLflow + provenance), logs.py (JSON logs), resilience.py (retry, breaker), tracing.py (OTel)
src/data/            ingest, validate, labels, split, kb                     (DVC stages, A + B)
src/training/        features, model, metrics, baseline, train, evaluate, pyfunc
src/registry/        register, promote (champion/challenger/rollback), bootstrap
src/monitoring/      drift (Evidently), simulate (SMS-style shift)
src/retraining/      retrain (challenger + gate), service (trainer API: drift loop, alerts, retrain, rollback)
src/serving/         main (FastAPI), protection, shadow, model_store, llm, telemetry, settings, static/ UI
tests/               unit + contract tests; tests/load/ Locust
deploy/compose/      prometheus/ (alerts, slo + tests), grafana/, loki/, alloy/, tempo/, alertmanager/
deploy/airflow/      DAGs + compose layer        deploy/k8s/  kustomize      deploy/cloud/  single-VM + Caddy
.github/             workflows (ci, deploy, release), dependabot.yml
docs/                demo.md, model_card.md, learning guide
```

### Interface contract (frozen for parallel work; change only here)

| Item | Value |
| --- | --- |
| App | `src.serving.main:app`, port **8000** |
| Endpoints | `POST /v1/escalation` `{"query": str}` -> `{escalate, probability, threshold, top_matches:[{kb_id,intent,score,text}], model_version}`; `POST /v1/chat` `{"query": str, "session_id"?: str}` -> `{answer, escalated, source: "llm"\|"extractive"\|"handoff", ticket_id?, tool_calls:[...], model_version, request_id}`; `GET /healthz` (process up), `GET /readyz` (model loaded), `GET /metrics` |
| Dockerfile | one root `Dockerfile`, two targets: `reproduce` (runs `make reproduce`) and `serve` (uvicorn, non-root uid 10001, `HEALTHCHECK` on `/healthz`) |
| Image | local `escalation-api:dev`; release `ghcr.io/<owner>/mlops-escalation-phase1:<tag>` |
| Model in image | `/app/models/champion` (env `MODEL_DIR`) |
| Env vars | `MODEL_DIR`, `LLM_ENABLED` (bool), `LLM_BASE_URL` (default `http://ollama:11434/v1` in compose), `LLM_MODEL` (default `llama3.2:3b`), `LLM_API_KEY`, `LLM_TIMEOUT_S` (20), `LOG_LEVEL`, `LOG_RAW_QUERIES` (false), `PREDICTION_LOG_PATH` (`/app/logs/predictions.jsonl`), `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` |
| Metrics (instrumentator) | `http_requests_total{handler,method,status}` (status grouped `2xx`...), `http_request_duration_seconds{handler,method}` histogram |
| Metrics (custom) | `support_escalation_decisions_total{decision="escalate"\|"answer"}`; `support_escalation_probability` histogram (buckets 0.1..1.0); `support_retrieval_top1_score` histogram (cosine, buckets 0.05..1.0); `support_answers_total{source="llm"\|"extractive"\|"handoff"}`; `support_llm_requests_total{outcome="ok"\|"timeout"\|"error"}`; `support_llm_latency_seconds` histogram; `support_tool_calls_total{tool,outcome}`; `support_model_info{model_version,data_version,git_sha}` = 1 |
| Drift metrics (Pushgateway, job `drift_monitor`) | `support_drift_share`, `support_drift_detected` (0/1), `support_drift_last_run_timestamp_seconds` |
| Logs | JSON lines on stdout: `ts, level, logger, msg, request_id, route, status, latency_ms, decision, model_version` |
| Compose ports | api `${API_PORT:-8000}`, mlflow 5000, trainer 127.0.0.1:8100, prometheus 9090, alertmanager 9093, pushgateway 9091, grafana 3000, loki 3100, alloy 12345, ollama 11434 (profile `llm`) |
| Trainer metrics | `support_retrain_runs_total{outcome="promoted"\|"rejected"\|"failed"}`, `support_retrain_duration_seconds`, `support_retrain_in_progress`, `support_registry_champion_version` |
| Registry | `escalation-model`; aliases `champion` (served), `previous` (rollback target), `challenger` (rejected / pending) |
| Escalation-rate alert band | 0.15 to 0.40 (offline rate is 0.26) |

---

## 3. Decisions

Format: decision, alternatives considered, why. "Frozen" means it came from the team's Day-1 decisions.

### 3.1 ML pipeline (Phase 1)

| # | Decision | Alternatives | Why |
| --- | --- | --- | --- |
| D1 | **Keep DVC + DagsHub remote** (frozen) | lakeFS, plain S3 | Already working and pushed; graders rebuild from HF without auth. |
| D2 | **Embeddings: sentence-transformers** (frozen), sweep `all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`, **both pinned to an HF commit SHA** | fastembed (ONNX, no torch), OpenAI embeddings | Frozen tool list. Published MTEB retrieval scores put bge-small ~10 points above MiniLM at a modest speed cost, so it's worth sweeping both. Both are 384-dim and run on CPU. |
| D3 | **Retrieval: exact cosine top-k in numpy** | FAISS, Qdrant, Chroma, pgvector | The KB has 1,200 entries: brute force takes under a millisecond. A vector DB only pays off once the KB reaches ~100k entries; that change is noted for later. |
| D4 | **Features** (as in the brief): top-1 score, top-1 minus top-2, mean top-k, top-k intent agreement, query length, query embedding | TF-IDF query features | The brief's design note says R1/R2 queries retrieve good answers, so retrieval scores alone can't catch them; the query embedding carries the intent signal. |
| D5 | **Classifiers: LogisticRegression + HistGradientBoosting** (scikit-learn), small grid | XGBoost, LightGBM | Both are in the frozen stack, so no new dependency. HGB is sklearn's LightGBM-style model and handles mixed features. |
| D6 | **Selection on val F1, threshold tuned on val, test scored once** (frozen) | cost-weighted F-beta | Same rule as the baseline, so the comparison is fair. A recall-weighted threshold is a later-phase product decision. |
| D7 | **Embedding cache on disk** (`.cache/embeddings/<model>@<rev>/<data_hash>.npy`, git-ignored) | a separate DVC `features` stage | Keeps the frozen stage list. Sweeping two models would otherwise re-embed 27k queries on every run. |
| D8 | **Evaluate gate**: the stage fails if the champion doesn't beat the baseline's test F1 and match its intent_hit@1 | report only | A failed gate stops `dvc repro` before `register`, so a worse model can't be registered. |
| D9 | **Registry: MLflow `escalation-model`, alias `champion`** (frozen), pyfunc with signature + input example | stages (Staging/Production) | MLflow deprecated stages in 2.9 in favour of aliases. DagsHub alias support isn't documented, so `register.py` checks it and falls back to a version tag. |
| D10 | **Stay on MLflow 2.22.x** | MLflow 3.x | DagsHub now supports 3.x, but upgrading changes B's pinned stack for no Phase 1 gain. Revisit for GenAI tracing in the final project. |
| D11 | **Local fallback store stays `sqlite:///mlflow.db`** (the doc said `file:./mlruns`) | file store | B already ships sqlite. It supports the registry and aliases, while the file store is being phased out in MLflow 3. Diverges from the doc; flagged in section 5. |
| D12 | **One command: `make reproduce`**, plus `python scripts/reproduce_check.py` (tolerance 1e-3) | tox, nox, Taskfile | Makefile is in the frozen layout. The Python script means Windows users without `make` can still run the check. |

### 3.2 Serving, agent, LLM (final project)

| # | Decision | Alternatives | Why |
| --- | --- | --- | --- |
| D13 | **FastAPI + Uvicorn**, Pydantic v2 schemas, `pydantic-settings` for config | BentoML, Flask, MLflow `models serve` | Industry default for Python ML APIs. Typed request/response, OpenAPI docs for free. MLflow serve can't host the agent logic. |
| D14 | **Model is baked into the image** from `models/champion/` (pulled by DVC in CI) and records its registry version | load `models:/escalation-model@champion` at startup | Containers start offline and reproducibly. Rollback = deploy the previous image tag. Registry loading stays available via `MODEL_URI`. |
| D15 | **LLM: Ollama, OpenAI-compatible API, default `llama3.2:3b`** (configurable, e.g. `mistral`), called with plain `httpx` (no LangChain) | Groq/OpenAI APIs, vLLM | Proposal says Llama/Mistral via Ollama. Free, local, no key. A 3B model is realistic on CPU. Any OpenAI-compatible provider can be swapped in through `LLM_BASE_URL`. |
| D16 | **Graceful degradation:** if the LLM is unreachable or slow (timeout), return the top KB answer verbatim and count it in a metric | fail the request | The system has to keep working in CI, on a laptop without Ollama, and during an LLM outage. |
| D17 | **(Deferred after the TA brief)** **Agent: LangGraph**, with three nodes: escalation gate (ML model), retrieve-and-answer (LLM + tools), handoff | hand-written loop, CrewAI, AutoGen | Proposal says multi-agent with tool-calling. LangGraph (MIT) is the common choice for this, gives an explicit inspectable graph, and LangSmith traces it with no extra code. The gate stays a plain function, not an LLM call. |
| D18 | **(Deferred)** **Tools are mock backends over a seeded SQLite DB** (`get_order_status`, `get_refund_status`, `create_ticket`) | real e-commerce API | There's no real backend. Tools sit behind an interface so a real API can replace them later. |
| D19 | **LLM tracing: LangSmith, opt-in** via `LANGSMITH_TRACING` / `LANGSMITH_API_KEY`; off and no-op when unset. **Langfuse (MIT, self-hosted) is the fully free alternative** | Arize Phoenix (Elastic License, source-available) | You named LangSmith, and its free tier is enough for a demo. Without a key nothing breaks. Langfuse is the drop-in if the team wants zero SaaS; ClickHouse acquired it in Jan 2026 and committed to keeping it open source. |

### 3.3 Observability

| # | Decision | Alternatives | Why |
| --- | --- | --- | --- |
| D20 | **Prometheus + Grafana** (proposal) | Datadog, New Relic | Free, the open-source standard, and named in the proposal. |
| D21 | **HTTP metrics: `prometheus-fastapi-instrumentator`** + a few custom `prometheus_client` metrics | OpenTelemetry SDK + collector | Gives RED metrics (rate, errors, duration) in a few lines and Prometheus scrapes them directly. OTel adds a collector we don't need yet; we can switch when distributed tracing is needed. |
| D22 | **Logs: JSON to stdout -> Grafana Alloy -> Loki** | Promtail, ELK | **Promtail reached end of life on 2026-03-02; Alloy replaces it.** Loki is cheaper to run than Elasticsearch and lives in the same Grafana. |
| D23 | **Alerts: Prometheus rules -> Alertmanager** | Grafana-managed alerts | Rules are versioned YAML in git, so they can be tested. |
| D24 | **Drift: Evidently (0.7.x), batch job** over the prediction log vs the train reference | NannyML, whylogs | Evidently is open source and supports text drift. A batch job keeps the API fast. The job pushes a few numbers to a **Prometheus Pushgateway** (Prometheus's recommended route for batch jobs) and writes an HTML report. |
| D25 | **Privacy:** the prediction log stores a hash of the query plus derived features (length, scores, decision), not raw text, by default | log raw text | Support queries contain PII. Raw logging can be turned on per environment for debugging. |

### 3.4 Delivery

| # | Decision | Alternatives | Why |
| --- | --- | --- | --- |
| D26 | **Docker: `python:3.11-slim`, multi-stage, CPU-only torch wheel, non-root, HEALTHCHECK** | full python image, conda | Smaller image and attack surface. CPU torch avoids roughly 2 GB of CUDA libraries. |
| D27 | **`docker compose` is the main deployment** (api, mlflow registry, bootstrap, trainer, prometheus, alertmanager, pushgateway, grafana, loki, alloy; `ollama` under a compose profile) | Kubernetes first | One command, runs on a laptop or one VM, and is what we can fully test here. |
| D28 | **Kubernetes: kustomize manifests** (Deployment, Service, HPA, probes, ConfigMap), tested on **minikube** (installed); monitoring via the `kube-prometheus-stack` Helm chart + ServiceMonitor | kind (best for CI), k3d (fastest) | Minikube is already on this machine. Same manifests run on any cluster. Helm isn't installed, so the chart step stays documented until Helm is installed. |
| D29 | **CI: GitHub Actions**: ruff lint/format, pytest, `dvc repro` on a PR with `dvc metrics diff` in the job summary, docker build + smoke test, gitleaks. **Release:** on tag, push the image to GHCR (`docker/metadata-action`, GHA layer cache) | Jenkins, GitLab CI, CML | Free for public repos and where the repo lives. GHCR is free for public images. Plain `dvc metrics diff` covers what CML's report adds, without the extra dependency. |
| D30 | **Cloud: one VM (Azure for Students / GCP trial / AWS credits) running the same compose stack + Caddy (HTTPS via `<ip>.sslip.io`), images pulled from GHCR by `deploy.yml`.** Managed PaaS options: Render free tier Render free tier (sleeps after 15 min, 5 GB bandwidth since Apr 2026); HF Docker Spaces (sources conflict on whether it's still free) | Fly.io (no free tier since Oct 2024) | All workflows stay local (no pushing). Check pricing pages before choosing. |
| D31 | **Lint/format: ruff**, config in `pyproject.toml`; `pre-commit` runs ruff + basic hygiene hooks | black + flake8 + isort | One fast tool replaces three. `pytest.ini` stays as is. |
| D32 | **Load test: Locust**, SLO targets: `/v1/escalation` p95 < 300 ms on CPU; `/v1/chat` p95 < 8 s with a CPU LLM | k6, JMeter | Python, so tests share the request schemas. |

### 3.5 Decisions made while building (2026-11-30)

| # | Decision | Alternatives | Why |
| --- | --- | --- | --- |
| D33 | **Explanations by word occlusion** (+ probability vs threshold, retrieval features, top-k KB answers) | SHAP KernelExplainer, LIME | Model-agnostic, needs no extra dependency, and reads naturally for end users. SHAP values on 384 embedding dimensions mean nothing to a person. Cost: one extra embedding per word (p50 110 ms with explanation). |
| D34 | **UI = one static HTML/JS page served by FastAPI** | Streamlit, Gradio, React | One container and one URL, no build step, same origin (no CORS). Streamlit/Gradio would add a second service for a single page. |
| D35 | **MLflow server inside compose as the live registry**; the API follows `@champion` by polling (30 s) plus a push `/admin/reload` from the trainer | DagsHub registry at runtime; restart on promotion | Promotion and rollback become alias moves with no redeploy. Works offline. DagsHub stays the team's experiment-tracking target. |
| D36 | **Drift reference = the champion's own scores on its threshold-tuning data** (val, or val + shifted val after a drift retrain) | training data; a fixed snapshot | "Drift" then means "traffic no longer looks like what this model was tuned on". After a promotion the reference moves with the model, so the alert resolves. |
| D37 | **Simulated drift = a new SMS/chat channel** (chat-speak, typos, dropped vowels, no placeholders), applied deterministically to Bitext queries | random noise; a held-out intent | Labels stay correct (they follow from the intent). It hurts the champion for real (F1 0.981 → 0.725), and a labelled batch of it is a realistic retraining input ("agents labelled the new channel's tickets"). |
| D38 | **Promotion policy:** challenger must not drop >0.005 on any clean-test metric (F1, PR-AUC, hit@1) **and** must beat the champion on shifted-test F1 | promote on validation only; manual approval | Safe: the fixed test set guards against regressions, and the shifted set proves the retrain was worth it. Manual approval stays possible through the `production` GitHub environment. |
| D39 | **Retraining refits the decision layer only** (frozen embedder + train-only KB) | fine-tune the embedder | Fast (about 2 min on CPU), deterministic, no KB leakage. Limitation: retrieval quality under drift doesn't improve (see README known limits). |
| D40 | **`requirements.lock` compiled with uv's CPU torch backend, with the PyTorch CPU index written into the file** | separate install step | A plain `pip install -r requirements.lock` gets CPU torch everywhere (CI, Docker, Windows), with no 2 GB of CUDA wheels. `make lock` regenerates it. |
| D41 | **`huggingface_hub` 0.26.5 → 2.5.0** (A's pin) | old sentence-transformers 3.x | sentence-transformers 6 / transformers 5 need hub ≥1.0. Verified: `dvc repro -f ingest` produced a byte-identical `bitext.parquet` (md5 `ef4d4e2d…`). |
| D42 | **Trainer = one FastAPI worker** (drift loop thread + alert webhook + retrain + rollback) | separate cron drift job + retrain job | Fewer moving parts. The trigger still goes through Prometheus → Alertmanager, so it is visible and testable. Single-flight lock + 15-min cooldown against alert storms. **A drift alert only retrains when a labelled batch exists that the champion wasn't trained on**: persistent drift without new labels stays an alert for a human, instead of a futile retrain on the same data. |
| D43 | **Airflow 3.4 orchestrates retraining** (optional layer `deploy/airflow`, `make up-airflow`): DAG `escalation_retrain` = check_preconditions → train_challenger → wait_for_training → gate → promote/keep → verify_serving → rollback_if_unhealthy; DAG `escalation_rollback` on demand. Runs every 15 min and on every DriftDetected alert (trainer relays it via the Airflow REST API) | in-process retrain only (D42); Prefect / Dagster; KubernetesPodOperator | Airflow is the most widely used orchestrator, and gives retries, run history, a graph UI and an audit trail per retrain. The DAG only calls the trainer's HTTP API, so the stock `apache/airflow` image works (no torch in Airflow; the official guidance is to keep heavy deps out of the scheduler). LocalExecutor + Postgres, no Redis/Celery: one machine. The gate is its own task (`retrain.gate` reads both models' scores from the retrain run), and a post-promotion check that the API really serves the new version rolls back automatically if it fails. Without the layer, D42 behaviour is unchanged (small VM). |
| D44 | **`src/` split into packages by responsibility**: `common` (MLflow/provenance, logs, resilience, tracing), `data`, `training`, `registry`, `monitoring`, `retraining`, `serving` | flat `src/` (Phase 1); one package per team member | 25 modules in one folder hid the architecture. Packages follow the lifecycle (data -> training -> registry -> serving -> monitoring -> retraining), so a reader finds code by asking "which stage?". Pure `git mv` + reference rewrite; `dvc repro` reproduced the committed metrics exactly. |
| D45 | **Retries: tenacity, exponential backoff with full jitter, transient errors only, Retry-After honoured** (`src/common/resilience.py`) on LLM, API reload, Airflow trigger, Pushgateway, model download; Airflow tasks use `retry_exponential_backoff` | fixed-delay retries; retry everything; hand-written loops | Retrying a 400 just repeats the failure; retrying in lock-step after an outage makes it worse (thundering herd), which jitter prevents. tenacity is the standard Python library (9.2.1). Attempts x cap stays under each caller's deadline. |
| D46 | **Circuit breaker on the LLM** (closed -> open after 3 failures -> half-open trial after 30 s), state exported as `support_llm_circuit_state` | pybreaker; timeouts only | Without it a dead LLM costs every chat request a 20 s timeout. Small own class (~50 lines) because pybreaker's async support is awkward and the pattern is worth reading; pybreaker 1.4.1 is the drop-in if more is needed. |
| D47 | **API protection layer** (`src/serving/protection.py`): per-client rate limit (slowapi/limits, sliding-window counter, 429 + Retry-After + X-RateLimit-*), optional API keys (X-API-Key, constant-time compare), load shedding (503 over MAX_INFLIGHT), 413 over 16 KB, security headers + CSP on the UI, CORS allow-list | rate limit in Caddy (needs a plugin); Redis-only limiter; no auth | Standard edge protections for a public ML endpoint: abuse and cost control, fair share between clients, fail-fast under overload instead of collapsing latency for everyone. In-memory storage is per process; `RATE_LIMIT_STORAGE_URI=redis://...` shares limits across replicas. API keys off by default so the demo UI stays open. |
| D48 | **Distributed tracing with OpenTelemetry -> Alloy (OTLP/HTTP :4318) -> Tempo 2.10**, Grafana links logs <-> traces via `trace_id` | Jaeger; Prometheus metrics only (D21) | D21 deferred OTel "until traces pay off"; with the trainer, Airflow and LLM calls in one request path they do. OTel is the vendor-neutral standard; Alloy was already running, so it doubles as the collector; Tempo fits the existing Grafana stack. Off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set. |
| D49 | **SLOs with multi-window multi-burn-rate alerts** (`deploy/compose/prometheus/slo.yml`): availability 99.5 % (no 5xx), latency 99 % < 500 ms; page at 14.4x (1h & 5m) / 6x (6h & 30m), ticket at 3x / 1x; rule unit tests with promtool | threshold alerts only (existing ApiHigh5xxRatio); Sloth/Pyrra generators | The Google SRE Workbook method: fast to fire on real outages, quiet on blips, quick to resolve. Hand-written (same output Sloth would generate) so the rules are readable for learning. |
| D50 | **Shadow deployment**: the API scores every request with `SHADOW_MODEL_URI` (default `@challenger`) after the response is sent and records agreement / probability delta | canary split; A/B test | Lowest-risk way to see a candidate on live traffic: users only ever get the champion. Complements the offline gate (fixed test set) with today's traffic. Background task, so zero added latency; no alias = no shadow. |
| D51 | **Load test with Locust and an SLO gate** (`tests/load/locustfile.py`, exits 1 if p95 > 500 ms or errors > 0.5 %) | k6; JMeter | Python team, Python test logic, live web UI. Locust kept out of the images (`requirements-dev.txt`). |
| D52 | **Quality gates**: coverage floor 55 % (pytest-cov, current ~60 %), DAG import check, promtool + Alloy + compose validation, actionlint-clean workflows; Dependabot (pip/docker/actions, majors of torch/transformers ignored) | no coverage gate; Renovate | Each is a cheap CI check that catches a whole class of mistakes. Floor just under the current figure: catches untested new code without chasing a number (pipeline stages are covered end to end by `dvc repro`). |
| D53 | **Model card** (`docs/model_card.md`, Mitchell et al. 2019) | none | Standard documentation of intended use, factors (writing style, rule groups), metrics and caveats; what a reviewer or auditor asks for first. |
| D54 | **Performance tuning from the load test**: `OMP_NUM_THREADS=1` in the serve image; shadow scoring sampled (`SHADOW_SAMPLE_RATE=0.25`) and skipped when busy | default torch threads; shadow every request | Measured with Locust, 10 users, laptop CPU: shadowing every request p95 **10 s**; without shadow p95 600 ms (gate fails); plus one torch thread per request p50 **49 ms**, p95 **210 ms**, 0 errors (gate passes). Concurrent requests each using all cores oversubscribe the CPU; concurrency should come from the request threadpool. A quarter of traffic is plenty to estimate agreement. |
| D55 | **Support agent = LangGraph 1.2 state machine** (`src/agent/`): the ML gate routes; escalations open a ticket with no LLM involved; otherwise the LLM answers with tools `search_kb`, `lookup_order` (mock order store), `create_ticket` (mock helpdesk JSONL), max 3 tool rounds, extractive fallback. LLM calls go through our own OpenAI-compatible client (retry + breaker + redaction) | LangChain `ChatOpenAI` + prebuilt ReAct agent; hand-written loop; CrewAI | Un-defers D17 (the proposal promised tool-calling). LangGraph gives an explicit, inspectable graph and LangSmith traces it; keeping our client keeps the resilience and privacy rules in one place and lets tests script the LLM. Mock tools have the real shape, so swapping in Zendesk or an order API changes only `tools.py`. |
| D56 | **GPU optional, CPU default**: `EMBED_DEVICE=cpu|cuda|auto`; GPU embeddings have their own cache key; `.venv-gpu` with CUDA torch for local work; images stay CPU | GPU everywhere; GPU images | Measured on the RTX 3050 (6 GB): bge-small embeds **2,380 texts/s on GPU vs 199 on CPU (12x)**, max vector difference 3.6e-7. The committed metrics were produced on CPU, so CPU stays the reproducible default; GPU is for fast experiments and retraining. The cloud VM and CI have no GPU. |
| D57 | **Agent evals with a golden set** (21 cases, `tests/evals/agent_golden.yaml`, `scripts/run_agent_evals.py`): route accuracy, tool selection, must-contain facts, groundedness (lexical + optional LLM judge), latency, tokens; thresholds are a gate. CI runs a deterministic stub LLM (no secrets); live mode uses the real LLM | DeepEval / RAGAS; LLM judge as the gate | Agent quality is about the *path* (right route, right tool) as much as the text. A stub-LLM run in CI still checks routing (real model), the graph, tools and the harness. LLM judges correlate only ~0.6-0.85 with people, so the judge is a second signal next to a cheap lexical groundedness check. |
| D58 | **Labelled batches versioned with DVC** (`data/new_batches.dvc`, `make version-batches`, local cache; push to the team remote only with approval) and **registry backups** (`scripts/backup_mlflow.py`, `make backup`: SQLite online backup + artifacts + compose volume) | git-ignored files only; no backups | Registry tags recorded *which* batches trained a version, but the files themselves could be lost; now their content hash is in git. Losing the registry loses model history and the aliases rollback depends on. |
| D59 | **Two-tier reproducibility check**: same machine = every metric within 1e-3 (`make reproduce`); cross-platform = headline metrics (F1, PR-AUC, hit@k, MRR) within 0.01, other metrics only reported (`--cross-platform`, used by CI and the Linux Docker image) | loosen everything to 0.01; regenerate the committed metrics on Linux | Found by the first GitHub CI run: retraining on the Linux runner gave test F1 0.9828 vs 0.9810 committed from Windows (val F1 0.9828 vs 0.9790; per-rule recall on ~300-row groups up to 0.010). CPU math libraries differ in the last float digits and the gradient-boosted trees bin features from the data, so a few borderline cases flip; the BM25 baseline (no floats in the model) matched exactly. Exact equality is only promised on the same platform; across platforms we promise the same quality. A fully pinned reference would come from the Linux Docker reproduce image. |
| D60 | **Third-party GitHub Actions pinned to full commit SHAs** (trivy-action v0.36.0, gitleaks-action v2, ssh-action v1); `actions/*` and `docker/*` stay on major tags; Dependabot updates both | tags everywhere | Found by the second CI run: `aquasecurity/trivy-action@0.33.1` no longer resolved. In March 2026 an attacker force-pushed 76 of 77 trivy-action tags to credential-stealing code (CVE-2026-33634); remediation deleted the unprefixed tags. A tag is a movable pointer, a commit SHA is not, so third-party code that runs with CI secrets is pinned by SHA. |
| D61 | **Live agent model `gpt-6-luna` with `LLM_REASONING_EFFORT=none`** (user's choice of model; set in `.env`, no code change) | keep `gpt-5-nano` + `minimal`; `gpt-5.6-luna` (tried, same constraint); use the Responses API to get reasoning with tools | The model rejects `minimal`, and on `/v1/chat/completions` it rejects function tools together with any reasoning effort (API 400 says use `/v1/responses` or `none`). `none` keeps the one OpenAI-compatible client that also works with Ollama, and the live eval passes every threshold with it. Model swaps are a config change, checked by `make agent-evals`. |

---

## 4. Changes to existing work (planned, kept minimal)

| Change | Files | Effect on others |
| --- | --- | --- |
| Move MLflow/provenance helpers (`load_dotenv`, `resolve_tracking_uri`, `git_sha`, `data_version`, `flatten`) from `baseline.py` into `src/common/tracking.py`; the baseline imports them | `src/training/baseline.py`, new `src/common/tracking.py` | No behaviour change. The brief planned this ("C will merge logging into a shared helper"). The baseline's dvc hash changes, so it reruns once; metrics must come out identical (checked). |
| Accept `DAGSHUB_USER_TOKEN` (doc name) as well as `DAGSHUB_TOKEN` (code name) | `src/common/tracking.py` | Both work. |
| Fill `train`/`evaluate`/`register` in `dvc.yaml` and `params.yaml` | `dvc.yaml`, `params.yaml` | Uses C's placeholders only. |
| Add dependencies; split runtime deps into `requirements-serve.txt` for a slim image | `requirements*.txt`, `requirements.lock` | `pip install -r requirements.lock` still installs everything. |
| README: model, reproduce, serve, deploy sections | `README.md` | Additive. |

Nothing in A's or B's logic (ingest, validate, labels, split, kb, metrics) changes.

---

## 5. Divergences from the work-division doc

| Doc says | We do | Reason |
| --- | --- | --- |
| Local fallback `file:./mlruns` | `sqlite:///mlflow.db` | Already shipped by B; registry + aliases; file store being phased out (D11). |
| `src/training/evaluate.py` holds metric functions | Metrics stay in B's `src/training/metrics.py`; `evaluate.py` is the stage | Metrics already exist and both models must use the same code. |
| `intent_hit@1` | `intent_hit_at_1` | MLflow metric names can't contain `@` (already B's convention). |

---

## 6. Roadmap: modules in build order

Each module runs one loop: **Plan** (update this doc) -> **Code** -> **Review** (tests, ruff, `dvc repro`,
check against acceptance criteria, update section 9). One local commit per module, no Claude trailer.

### Phase 1 completion (C's tasks C2 to C8)

| # | Module | Acceptance criteria |
| --- | --- | --- |
| M0 | Tooling: `pyproject.toml` (ruff), `.pre-commit-config.yaml`, `Makefile`, `.env.example` update, git-ignore `models/` cache + `.cache/` | `ruff check` clean on new code; existing 40 tests still pass |
| M1 | `src/common/tracking.py` + baseline refactor | Baseline metrics byte-identical after `dvc repro baseline`; unit tests for `data_version` + tracking-URI resolution |
| M2 | `src/training/features.py`: pinned embedding models, cosine top-k, retrieval + query features, disk cache | Unit tests on the 54-row fixture; same shape and values on rerun |
| M3 | `src/training/train.py`: grid (2 embedders x LR/HGB x small hyperparams, about 8 to 12 runs), each a run named `train-<model>-<desc>`, champion selected on val F1, saved to `models/champion/` | At least one run beats the baseline's val F1; all runs logged with params, `data_version`, seed, git SHA |
| M4 | `src/training/evaluate.py`: test once, comparison table vs `baseline-bm25`, confusion matrix + PR curve PNGs, `reports/registered_metrics.json`, gate (D8) | Gate passes; artifacts logged |
| M5 | `src/registry/register.py`: pyfunc model with signature + input example, `escalation-model` + alias `champion`, load-and-predict check | `mlflow.pyfunc.load_model("models:/escalation-model@champion")` predicts |
| M6 | `Dockerfile` (reproduce image), `make reproduce` / `reproduce-check`, `scripts/export_runs.py` (CSV), README | Docker build and run reproduce metrics within 1e-3 locally |

### Final project

| # | Module | Acceptance criteria |
| --- | --- | --- |
| M7 | FastAPI service: `POST /v1/escalation`, `POST /v1/chat`, `/healthz`, `/readyz`, `/metrics`; JSON logs with request id | TestClient tests; p95 < 300 ms for escalation locally |
| M8 | Agent (LangGraph) + mock tools + Ollama client + extractive fallback | Works with Ollama down (fallback) and up; tool call shown in a test with a stubbed LLM |
| M9 | Optional LangSmith tracing | No key -> no-op; key -> traces (documented, untestable here without a key) |
| M10 | Serving image + `docker-compose.yml` (api, prometheus, grafana, loki, alloy, alertmanager, ollama profile) | `docker compose up` -> API healthy, Prometheus target up, Grafana dashboard shows traffic |
| M11 | Grafana dashboard JSON + alert rules (error rate, p95 latency, escalation-rate band, LLM fallback rate) | Dashboard provisioned automatically; `promtool check rules` passes |
| M12 | Prediction log + Evidently drift job + drift metrics | Report generated from synthetic traffic |
| M13 | GitHub Actions `ci.yml` + `release.yml`, gitleaks, pre-commit | Workflows lint-checked locally (`actionlint` if available); not pushed |
| M14 | Kubernetes manifests (kustomize) + minikube runbook + ServiceMonitor | `kubectl apply -k` works on minikube (if it starts here) |
| M15 | Locust load test + SLO notes | Report of a local run |
| M16 | Docs: README overhaul, runbook, evidence pack checklist | Clean-clone walkthrough written |

---

## 7. Observability plan

**Metrics** (all prefixed `support_`):

| Metric | Type | Labels | Use |
| --- | --- | --- | --- |
| `http_requests_total`, `http_request_duration_seconds` | counter / histogram | handler, method, status | RED dashboard, latency SLO (instrumentator) |
| `support_escalation_decisions_total` | counter | decision | Escalation rate. Offline it's ~26%; an alert fires if the 1-hour rate leaves a configured band |
| `support_escalation_probability` | histogram | | Score distribution shift (cheap drift signal) |
| `support_retrieval_top1_score` | histogram | | Falling scores mean questions are moving outside the KB |
| `support_llm_requests_total`, `support_llm_latency_seconds` | counter / histogram | outcome (ok/timeout/error/fallback) | LLM health and fallback rate |
| `support_tool_calls_total` | counter | tool, outcome | Agent behaviour |
| `support_model_info` | gauge (=1) | model_version, data_version, git_sha | Which model is live |
| `support_drift_share`, `support_drift_detected` | gauge | | Pushed by the drift job |

**Dashboards:** API overview (RED + SLO), model behaviour (escalation rate, score distributions,
retrieval scores, model version), LLM/agent (latency, fallback, tool calls), logs panel (Loki).

**Alerts:** 5xx rate > 5% for 5 min; p95 latency above SLO for 10 min; escalation rate outside the band
for 30 min; LLM fallback rate > 20% for 10 min; drift detected; target down.

**Logs:** one JSON line per request (request_id, route, latency, decision, model_version, no raw query by
default). **Traces:** LangSmith for agent/LLM steps when enabled.

---

## 8. Security and secrets

- Secrets only in env vars or git-ignored files (`.env`, `.dvc/config.local`). `.env.example` lists names only.
- gitleaks in CI and pre-commit. The container runs as a non-root user; dependencies are pinned.
- Pickled model artifacts are loaded only from our own registry or DVC remote (sklearn models are pickles).
- API input validation: max query length (500 chars, same as the validation gate); no raw-query logging by default.
- Grafana admin password comes from env, not the default `admin/admin`.

---

## 9. Progress log

| Date | Module | Result |
| --- | --- | --- |
| 2026-11-30 | setup | `rough-dev` created from `main` (a96b9d6). 40 tests pass, DVC up to date. Plan written. |
| 2026-11-30 | M0 | ruff config, Makefile, pre-commit, `.env.example`, interface contract. Existing code lint-clean (one per-file ignore for B's `kb.py`, to avoid a cosmetic stage-hash change). |
| 2026-11-30 | M1 | `src/common/tracking.py`; baseline refactored onto it. `dvc repro baseline`: metrics **byte-identical**. |
| 2026-11-30 | M2 | features + `EscalationModel` artifact; 8 unit tests with a fake encoder. |
| 2026-11-30 | M3 | 16-run sweep logged to MLflow. Champion `train-hgb-bge-small-k5` val F1 **0.979** (baseline 0.440). bge-small beat MiniLM in all 8 paired configs, matching the MTEB research. |
| 2026-11-30 | M4 | Test scored once: F1 **0.981**, PR-AUC 0.999, hit@1 0.903 (baseline 0.463 / 0.554 / 0.723). Gate passed. |
| 2026-11-30 | M5/M6 | `escalation-model` v1 registered, alias `champion`, reloads and predicts. reproduce check, runs export. |
| 2026-11-30 | M7 | API + UI. 13 API tests. Real model: p50 31 ms / p95 48 ms (no explanation), p50 109 ms with explanation. (Windows `localhost` adds ~200 ms through IPv6 fallback; 127.0.0.1 doesn't.) |
| 2026-11-30 | M8-M11 | Dockerfile (3 targets), drift simulation + Evidently monitor, trainer, bootstrap, CI eval gate, deploy workflow. Local closed loop: shifted F1 0.725 → **0.848**, clean F1 0.981 → 0.987, **promoted v2**; rollback v2→v1→v2 verified. 82 tests pass. promtool/amtool/actionlint/compose config all pass. |
| 2026-11-30 | live stack | Full compose stack run locally (API on 8001). Fixes found live: (1) Evidently's default Wasserstein test flagged **clean** 150-sample windows (share 0.5), so switched to K-S: clean 0.0, shifted 1.0; (2) Loki's distroless image couldn't write its volume, so a `loki-init` chown one-shot; (3) the first drift webhook was lost because I recreated the trainer while it was being handled, so `/alerts` now logs ignored payloads. Verified: bootstrap registers v1, API loads `@champion` from the registry, drift share 1.0 on SMS traffic, DriftDetected fires, Alertmanager → trainer webhook, in-container retrain (230 s) promotes v2 (shifted F1 0.725 → 0.851), **API hot-swaps to v2 with no restart**. |
| 2026-11-30 | review | Independent review (fresh reviewer agent, read-only), 11 findings, 10 fixed: non-numeric `test_*` tag crashed `tags_to_metrics` on re-register; GHCR image names must be lowercase; `workflow_run` could deploy a fork PR named `main` (now push-only); LangSmith would have recorded `settings` (API key, admin token) and the raw query (now redacted to sizes); retrain bookkeeping now counts batches used by *any* version (rejected attempts and rollbacks no longer cause repeat retrains); atomic single-flight; `/alerts` off the event loop; drift window tails the log and skips half-written lines; constant-time token checks, prod requires `ADMIN_TOKEN`/`GRAFANA_ADMIN_PASSWORD`, Caddy blocks `/admin/*`; all compose ports bound to 127.0.0.1 (MLflow is unauthenticated and the API loads pickles from it). Not changed: the benchmark file isn't a DVC dep of `evaluate` (CI starts from a clean checkout, so the gate always runs there; a local cached `dvc repro` can skip it, so use `make reproduce`, which forces). 87 tests pass. |
| 2026-11-30 | M12 | Cloud VM kit (Caddy + sslip.io, setup script, runbook), closed-loop Grafana panels, README, demo script. |
| 2026-11-30 | orchestration | Airflow 3.4 layer (D43). Live: alert relayed to a DAG run that skipped (no new data); manual run trained, gated, promoted v4, `verify_serving` ok. |
| 2026-11-30 | refactor | `src/` split into 7 packages (D44); `dvc repro` + `reproduce_check.py` gave identical metrics. |
| 2026-11-30 | hardening | Rate limiting, API keys, load shedding, security headers, retries + jitter, LLM circuit breaker, shadow scoring, OTel -> Tempo, SLO burn-rate rules + promtool tests, reliability dashboard, Locust, coverage floor, Dependabot, model card (D45-D53). |
| 2026-11-30 | review #2 | 7 important findings fixed with tests: DAG rolled back a healthy champion when *training* failed; made-up API keys bypassed the rate limit; chunked bodies skipped the size limit; cancelled LLM call wedged the breaker half-open; all users shared Caddy's IP budget; API keys broke the DAG's verify; non-idempotent gate/Airflow trigger. |
| 2026-11-30 | live verification | 429 + headers, CSP, traces in Tempo with `trace_id` in logs, shadow v3 vs v4, 5 rule groups, 3 dashboards. Bugs found live: empty SLI with zero 5xx (`or vector(0)`); load test failed its SLO (p95 10 s) -> sampled shadow + `OMP_NUM_THREADS=1` -> p50 49 ms, p95 210 ms (D54). Airflow: scheduled run trained v5 -> gate -> verify -> `release_done`; duplicate alert mapped to the same run id. |
| 2026-12-01 | agent + evals | LangGraph agent with tools (D55) and a 21-case eval gate (D57): stub mode 21/21 (route, tools, contains, groundedness), p50 62 ms. Live in compose: escalation opened a real ticket; with no OpenAI key the answer path fell back to extractive and was counted in the metrics. |
| 2026-12-01 | GPU + safety | `EMBED_DEVICE` (D56): RTX 3050 2,380 vs CPU 199 texts/s, max diff 3.6e-7. Drift batches DVC-tracked, registry backup (~670 MB incl. the compose volume) (D58). |
| 2026-12-01 | review #3 | 6 important findings fixed with tests (128 pass): round cap could loop into a 500; empty LLM replies shown blank; handoff failed on a helpdesk write error; LangSmith outputs not redacted; eval gate passed on missing metrics; VM setup broke without the DVC batch dir. Also found live: inline comments in `.env` were read as values by compose. |
| 2026-12-01 | CI on GitHub | Branch pushed (no PR; gitleaks: 0 leaks in 34 commits). Run 1: 5/6 green, pipeline failed the reproduce check (Linux test F1 0.9828 vs Windows 0.9810) -> D59 cross-platform tolerance. Run 2: pipeline green, docker could not start (`trivy-action@0.33.1` deleted after the 2026 tag hijack) -> D60 SHA pinning. Run 3: **all 7 jobs green** (lint, test, security, observability-config, airflow-dags, pipeline incl. model + agent eval gates, docker build + smoke + Trivy). |
| 2026-12-01 | live agent eval | Keys pasted; all three authenticate. Model switched to `gpt-5.6-luna`: first live run failed (tool_selection 0.0, breaker opened) because the model rejects tools + reasoning on Chat Completions; with `reasoning_effort=none` (D61) the gate PASSES (route 1.0, tools 1.0, contains 0.93, groundedness 0.93, judge 1.0). Then switched to `gpt-6-luna` (same constraint, checked first): PASS, route 1.0, tools 1.0, contains 0.857, groundedness 1.0, judge 1.0, p50 3.2 s, 28k tokens. |

---

## 10. Research log

Searches run 2026-11-30 to check that choices are current. Findings that changed or confirmed a decision:

| Topic | Finding | Decision | Source |
| --- | --- | --- | --- |
| MLflow stages vs aliases | Stages deprecated from 2.9, removal planned for a future major; aliases are the replacement (champion/challenger) | D9 | [mlflow#10336](https://github.com/mlflow/mlflow/issues/10336), [MLflow registry docs](https://mlflow.org/docs/latest/ml/model-registry) |
| DagsHub + MLflow | DagsHub supports MLflow 3.x and the registry; alias support not documented | D9, D10 (check at runtime) | [DagsHub blog](https://dagshub.com/blog/dagshub-now-supports-mlflow-3-x/) |
| FastAPI metrics | instrumentator = simplest Prometheus-native RED metrics; OTel needs a collector, pays off with traces | D21 | [instrumentator](https://github.com/trallnag/prometheus-fastapi-instrumentator), [PromLabs](https://promlabs.com/blog/2025/07/17/why-i-recommend-native-prometheus-instrumentation-over-opentelemetry/), [fastapi-observability](https://github.com/blueswen/fastapi-observability) |
| Log shipping | Promtail EOL 2026-03-02; Alloy is the replacement, with a converter | D22 | [Loki docs: Promtail](https://grafana.com/docs/loki/latest/send-data/promtail/), [Alloy migration](https://grafana.com/docs/alloy/next/set-up/migrate/from-promtail/) |
| LLM tracing | Langfuse core MIT, free self-host; LangSmith self-host is enterprise-only; LangSmith supports OTel; ClickHouse acquired Langfuse Jan 2026 | D19 | [Langfuse vs LangSmith](https://js-sdk-v4-docs-snapshot.langfuse.com/faq/all/langsmith-alternative/), [DataCamp](https://www.datacamp.com/id/blog/langfuse-vs-langsmith) |
| Drift monitoring | Evidently open source, text drift via domain classifier + text descriptors; latest seen 0.7.23 (Sep 2026); API changed since 0.4 | D24 (check the API when building M12) | [PyPI evidently](https://pypi.org/project/evidently/), [text drift tutorial](https://www.evidentlyai.com/blog/tutorial-detecting-drift-in-text-data) |
| Embedding models | MTEB retrieval: bge-small-en-v1.5 53.9 vs all-MiniLM-L6-v2 42.9; MiniLM smaller/faster | D2 (sweep both) | [Supermemory benchmark](https://supermemory.ai/blog/best-open-source-embedding-models-benchmarked-and-ranked/), [General Compute](https://www.generalcompute.com/blog/embedding-model-benchmarks-speed-vs-quality-for-rag-retrieval) |
| Local LLM | Ollama serves an OpenAI-compatible API at `:11434/v1`; small models are viable on CPU; warm replies are much faster than cold | D15, D16 | [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) |
| CI/CD | Tests gate the image build; `docker/build-push-action` + GHA cache; GHCR via `GITHUB_TOKEN`; metadata-action tags; gitleaks/Trivy as security gates | D29 | [GitHub blog: MLOps with Actions](https://github.blog/ai-and-ml/machine-learning/using-github-actions-for-mlops-data-science/), [DuqueOM portfolio CI](https://duqueom.github.io/ML-MLOps-Portfolio/architecture/cicd) |
| Local Kubernetes | kind for CI, k3d fastest locally, minikube fullest feature set | D28 (minikube is installed) | [Kind vs k3d vs Minikube 2026](https://devopsboys.com/blog/kind-vs-k3d-vs-minikube-local-kubernetes-2026), [reintech comparison](https://reintech.io/blog/kind-vs-minikube-vs-k3d-local-kubernetes-comparison) |
| Free hosting | Render free sleeps after 15 min, bandwidth cut to 5 GB (Apr 2026); HF Docker Spaces may now need PRO (sources conflict); Fly.io free ended Oct 2024 | D30 (documented only) | [snapdeploy state of free hosting](https://snapdeploy.dev/state-of-free-hosting), [Fly.io python hosting](https://fly.io/learn/python-hosting/) |
| Orchestration | Airflow 3.4.0 current (Nov 2026); official compose uses Celery + Redis; LocalExecutor is enough for one machine | D43 | [Airflow announcements](https://airflow.apache.org/announcements/), [Running Airflow in Docker](https://airflow.apache.org/docs/apache-airflow/stable/howto/docker-compose/index.html) |
| Rate limiting | slowapi (on `limits`) is the common FastAPI choice; return 429 + Retry-After + X-RateLimit-*; in-process storage is per instance, use Redis when scaled out | D47 | [slowapi guide (2026)](https://adhdecode.com/articles/fastapi/fastapi-rate-limiting-slowapi/), [limits vs slowapi](https://www.pistack.xyz/posts/2026-07-02-python-rate-limiting-limits-slowapi-flask-limiter-django-ratelimit/), [token bucket](https://www.freecodecamp.org/news/token-bucket-rate-limiting-fastapi/) |
| Retries / circuit breaker | tenacity with jittered exponential waits (`wait_random_exponential`), retry transient errors only, size waits against the caller's timeout; pybreaker 1.4.1 is the established breaker | D45, D46 | [Retry with backoff and jitter](https://knowledgelib.io/software/patterns/retry-exponential-backoff/2026), [pybreaker](https://pypi.org/project/pybreaker/), [breaker comparison](https://bagowix.github.io/interlock/comparison/) |
| Tracing | FastAPI + OTel -> collector -> Tempo; trace_id in JSON logs; Grafana `tracesToLogsV2` / Loki derived fields link the two | D48 | [otel-fastapi-lab](https://github.com/0niStack/otel-fastapi-lab), [logs-traces correlation lab](https://github.com/lm-academy/opentelemetry-course/blob/main/labs/section-single-system/lab-logs-traces-correlation.md) |
| SLOs | Multi-window burn rates 14.4/6/3/1 on 1h-5m / 6h-30m / 1d-2h / 3d-6h; Sloth and Pyrra generate the same rules | D49 | [Sloth alert rules](https://sloth.dev/slo-plugins/core/alert_rules_v1/), [Sloth and Pyrra](https://computingforgeeks.com/slo-sloth-pyrra-prometheus-burn-rate-alerts/) |
| Load testing | Locust for Python teams (live UI, Python logic); k6 for JS teams and CI thresholds | D51 | [k6 vs Locust 2026](https://pflb.us/blog/k6-vs-locust/) |
| Shadow / production readiness | Shadow mode = lowest-risk evaluation on live traffic before a split; Google ML Test Score: 28 tests across data, model, infra, monitoring; model cards (Mitchell et al.) | D50, D53 | [Deployment strategies](https://www.amirhessam.com/two-cents/mlops-deployment-strategies.html), [ML Test Score paper](https://research.google.com/pubs/archive/46555.pdf), [Model cards guide](https://aisecurityandsafety.org/en/guides/model-cards-documentation/) |
| LLM for the agent | GPT-5 nano is OpenAI's cheapest model with function calling ($0.05 / $0.40 per 1M tokens, Nov 2026) | D55 (`LLM_MODEL=gpt-5-nano`, reasoning_effort minimal) | [pricepertoken](https://pricepertoken.com/pricing-page/provider/openai), [APIpulse](https://www.getapipulse.com/blog-gpt5-nano-pricing.html) |
| Agent framework | LangGraph 1.2.x is current (1.2.24) | D55 | [LangGraph releases](https://github.com/langchain-ai/langgraph/releases) |
| Agent evals | Golden sets of (input, expected trajectory, output); score tool calls separately from the answer; LLM judges need rubrics and calibration (~0.6-0.85 agreement with people) | D57 | [agent eval chapter](https://medium.com/@vinodkrane/chapter-8-agent-evaluation-for-llms-how-to-test-tools-trajectories-and-llm-as-judge-788f6f3e0d52), [LangChain eval guide](https://www.langchain.com/resources/how-to-evaluate-llms), [FutureAGI playbook](https://futureagi.com/blog/llm-evaluation-playbook-2026/) |
| CI supply chain | trivy-action tags hijacked 2026-03-19 (76/77 tags, ~12 h window); unprefixed tags deleted, v-prefixed restored; guidance: pin actions by commit SHA | D60 | [GitHub advisory GHSA-69fq-xp46-6x23](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23), [StepSecurity](https://www.stepsecurity.io/blog/trivy-compromised-a-second-time---malicious-v0-69-4-release), [Snyk](https://snyk.io/articles/trivy-github-actions-supply-chain-compromise/) |
| Model-specific API parameters | `gpt-5.6-luna` and `gpt-6-luna` accept reasoning_effort none/low/medium/high/xhigh (not `minimal`), and on Chat Completions only `none` when function tools are sent | D61 | OpenAI API 400 responses, 2026-12-01 (first-hand) |

---

## 11. Open questions and risks

| Item | Plan |
| --- | --- |
| DagsHub alias API may not work | `register.py` checks for it and falls back to a `champion=true` version tag; logged in this doc |
| Torch CPU wheel makes the image large (measured: serve image 2.77 GB uncompressed, torch alone 814 MB; no CUDA) | Multi-stage build, CPU index URL. fastembed (ONNX) is the fallback if the size hurts, at the cost of matching embeddings exactly between train and serve |
| Templated data makes the escalation task easy (expect very high F1) | State it plainly in the README's known limits; the grouping already removes trivial copies |
| Ollama on CPU is slow on the first (cold) reply | Warm-up call at startup, timeout + extractive fallback (D16) |
| Minikube may not start on this machine (Docker driver) | Manifests are still delivered and validated with `kubectl apply --dry-run=client` |
| **Live URL needs a cloud account (yours)** | Everything is scripted (`deploy/cloud/`). Create the VM, run `setup-vm.sh`, set the `DEPLOY_*` secrets. Not done here: it needs your credentials and it publishes the service. |
| **Pushing to GitHub** (needed for CI/deploy to run) | Working branch pushed (branch only, removable); CI fully green on it. Deploy still needs `main` and a VM. |
| Port 8000 is used by another local app on this machine | Compose host port is `API_PORT` (default 8000); local tests used 8001. |
