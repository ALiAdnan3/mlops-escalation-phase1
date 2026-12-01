# mlops-escalation-phase1

An autonomous customer-support system: given a customer query and a knowledge base (KB) of support answers,
it **retrieves** the best answers and **decides whether to escalate** to a human. The decision comes from a
trained, versioned, gated model, not from the LLM. Around it sits a production loop: serving API + UI with
explanations, eval-gated CI/CD, live observability, and drift-triggered retraining with safe promotion and
rollback.

Pipeline (DVC): `ingest → validate → split → build_kb → baseline → train → evaluate → register`

Design decisions, research sources and progress are recorded in
[ARCHITECTURE_AND_DECISIONS.md](ARCHITECTURE_AND_DECISIONS.md).

## Results (test split, scored once)

| | baseline-bm25 (run #0) | champion (HGB on bge-small retrieval + query features) |
| --- | ---: | ---: |
| escalation F1 | 0.463 | **0.981** |
| escalation PR-AUC | 0.554 | **0.999** |
| intent_hit@1 / @5 | 0.723 / 0.908 | **0.903 / 0.977** |
| MRR | 0.805 | **0.938** |

Closed loop on a simulated new channel (SMS-style text): the champion drops to **F1 0.725** on the shifted
test set; the retrained challenger reaches **0.848** without losing anything on the clean test set
(0.987), so it is promoted. Details in [Closed loop](#closed-loop-drift--retrain--promote--rollback).

## Quick start

```bash
git clone https://github.com/ALiAdnan3/mlops-escalation-phase1.git
cd mlops-escalation-phase1
python -m venv .venv            # Python 3.11
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock   # exact versions; CPU-only torch (the lock carries the PyTorch CPU index)
make reproduce                     # dvc repro -f + check against the registered metrics (tolerance 1e-3)
pytest
```

No `make` (Windows)? Run the lines under each Makefile target directly, e.g. `dvc repro -f` then
`python scripts/reproduce_check.py`. Or reproduce fully inside Docker:

```bash
docker build --target reproduce -t escalation-reproduce .
docker run --rm escalation-reproduce
```

`ingest` downloads from Hugging Face at a pinned revision and MLflow falls back to a local
`sqlite:///mlflow.db`, so no account is needed anywhere.

## Data

- **Source:** [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
  pinned to commit `430d1a89bd93bd1fa23c16f29dd53e73f0087443` (`params.yaml → ingest.hf_revision`).
- **Verified contents:** 26,872 rows, 27 intents, 11 categories (frozen in `configs/schema.yaml`).
- `data/raw/bitext.parquet` is the untouched download; `data/interim/validated.parquet` adds a stable
  integer `row_id` (row position in the pinned raw file).

## Validation gate (`validate` stage)

`src/data/validate.py` runs a Pandera schema and exits non-zero on any failure, so `dvc repro` stops before
training. It always writes `reports/validation.json` (pass/fail, each failed rule with examples, dataset stats).

| Rule | Check |
| --- | --- |
| `required_columns` | `instruction`, `response`, `category`, `intent`, `flags` exist |
| `not_nullable`, `is_string`, dtype | no nulls; text columns hold strings |
| `not_blank`, `length_bounds` | no empty/whitespace text; instruction 3–500 chars, response 3–3000 chars |
| `known_values` | intent in the 27 known intents, category in the 11 known categories |
| `intent_category_consistent` | each intent sits in its own category |
| `flag_letters` | flags are upper-case letter codes |
| `duplicate_rate` | exact `(instruction, intent)` duplicates ≤ 10% (observed 8.3%: queries are templated) |
| `min_rows_per_intent`, `min_total_rows` | every intent has ≥ 500 rows; ≥ 20,000 rows overall |

Thresholds live in `params.yaml → validate`. Tests: `pytest tests/test_validate.py` feeds deliberately
corrupted copies of a 54-row real fixture (missing column, null/unknown intent, unknown category, empty
text, wrong dtype, overlong text, intent/category mismatch, duplicate flood, missing intent, bad flags)
and asserts each fails with a clear message, and that the stage exits non-zero without writing output.

## Labels, leak-free splits, KB and baseline (Member B)

**Labels** (`configs/labels.yaml`, frozen): `label_escalate` is a rule on the Bitext intent.
R1 human/complaint (`contact_human_agent`, `complaint`), R2 high-risk (`payment_issue`, `delete_account`),
R3 out of KB (`switch_account`, `newsletter_subscription`, `review`), R0 everything else. Positive rate 26.0%.

**Split** (`split` stage, `src/data/split.py`). Bitext queries are templated, so near-identical twins exist
("i want assistance canceling order" / "i need assistance canceling order"); a random row split would leak
15.5% of test queries as exact copies of train queries. Instead:
1. normalise queries (lowercase, drop `{{placeholders}}`, digits, punctuation);
2. within each intent, link queries whose TF-IDF character n-gram cosine is >= 0.85 and take connected
   components as `group_id` (threshold justified in `reports/eda.md`);
3. assign whole groups to train/val/test (70/15/15) with a greedy per-intent fill, so every intent and the
   positive rate (26.0%) are balanced in every split.

**KB** (`build_kb` stage, `src/data/kb.py`): response texts of **train rows only**, R3 intents removed (so those
queries have no answer and should escalate), de-duplicated, capped at 50 per intent: 1,200 entries.

**Leakage evidence** (`pytest tests/test_split.py`): no `group_id` shared across splits; no identical
normalised query across splits; no same-intent pair with similarity >= 0.85 across splits; every KB entry is a
train row; no R3 intent in the KB; labels equal the YAML rules; balanced shares; same seed gives identical files.

**Baseline, run #0** (`baseline` stage, `src/training/baseline.py`): BM25 over the KB; escalate if the query contains
an explicit human/complaint keyword or the top-1 BM25 score per query token is below tau (tuned on val only).
Metrics (shared code in `src/training/metrics.py`): intent_hit_at_1/5 and MRR on in-KB queries; escalation precision,
recall, F1, PR-AUC on all queries. Written to `reports/baseline_metrics.json` and logged to MLflow as `baseline-bm25`.

**MLflow credentials.** Runs go to DagsHub when `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` are set (environment or
a git-ignored `.env`, see `.env.example`). Without them the stage logs to a local `sqlite:///mlflow.db`, so
graders can run `dvc repro` with no account. All team runs used for submission must be on DagsHub.

## DVC setup (team members)

Data is tracked by DVC (`dvc.yaml` + `dvc.lock` in git, file contents in the DagsHub remote).

**One-time remote setup.** Credentials go in `.dvc/config.local`, which git ignores. Never commit a token.

```bash
# committed config (already in .dvc/config once the owner has run it):
dvc remote add -d origin s3://dvc
dvc remote modify origin endpointurl https://dagshub.com/<dagshub-owner>/mlops-escalation-phase1.s3

# each member, locally only:
dvc remote modify origin --local access_key_id     <your-dagshub-token>
dvc remote modify origin --local secret_access_key <your-dagshub-token>
```

**Daily commands**

```bash
git pull && dvc pull                 # get code + matching data
dvc repro <stage>                    # rerun a stage and anything upstream that changed
dvc status                           # what is out of date
dvc dag                              # show the pipeline
git add dvc.lock <changed files> && git commit -m "..."   # commit dvc.lock WITH the code that produced it
dvc push                             # upload data outputs to the remote
```

**Handoff:** commit, `dvc push`, then post the commit hash and file path in the team chat. The receiver
runs `git pull && dvc pull` and confirms.

Graders do not need DagsHub access: `dvc repro` regenerates all data from the pinned Hugging Face revision.

## Primary model, tracking and registry (Member C)

**Features** (`src/training/features.py`): queries and KB answers are embedded with a sentence-transformers model
pinned to an HF commit (`params.yaml → features.embedders`), L2-normalised, exact cosine top-k in numpy
(1,200 KB entries, so no vector DB). Per query: top-1 score, top-1 minus top-2, mean top-k, top-k intent
agreement, query length, plus the query embedding. Retrieval scores alone can't catch R1/R2 (a complaint
still retrieves a good answer), so the embedding is part of the input.

**Training** (`train` stage): grid of 2 embedders (all-MiniLM-L6-v2, bge-small-en-v1.5) × top_k {5, 10}
× {LogisticRegression C ∈ {0.1, 1, 10}, HistGradientBoosting}: 16 runs, each an MLflow run
`train-<model>-<embedder>-k<k>-<hp>` with all params, `data_version`, seed, git SHA and val metrics. The
threshold is tuned on val (max F1, like the baseline's tau); the champion is chosen on val F1. bge-small
won every paired comparison (val F1 0.970-0.979 vs 0.964-0.970). Embeddings are cached in `.cache/`.

**Evaluation gate** (`evaluate` stage): the saved artifact (exactly what is served) is scored on test once.
The stage exits non-zero, which stops `dvc repro` and CI, unless the candidate beats the baseline's test
F1, matches its intent_hit@1, and is not worse than the **production benchmark** by more than 0.005 on F1,
PR-AUC and intent_hit@1. The benchmark is `reports/registered_metrics.json` from `main`, and the check only
applies if it was measured on the same test file (md5). Outputs: `reports/candidate_metrics.json`,
`reports/comparison.md`, `reports/figures/{confusion_matrix,pr_curve}.png`.

**Registry** (`register` stage): the model directory is logged as an MLflow pyfunc (signature + input
example), registered as `escalation-model`, tagged with data_version, git SHA and test metrics, and given
the alias `champion` if it passes the champion/challenger policy (`src/registry/promote.py`). Otherwise it gets
`challenger`. MLflow deprecated stages in favour of aliases. The stage reloads
`models:/escalation-model@champion` and predicts as a final check.

Evidence: `make evidence` exports every MLflow run to `docs/submission/mlflow_runs.csv`.

## Serving API + UI

`make serve` (or `docker compose up`) → <http://localhost:8000> (UI) and <http://localhost:8000/docs> (OpenAPI).

| Endpoint | What it does |
| --- | --- |
| `POST /v1/escalation` | decision, probability vs threshold, top-3 KB answers, retrieval features, **word-level explanation** |
| `POST /v1/chat` | the support agent: hands off to a human with a ticket, or answers with the LLM and tools (`tool_calls` in the response), else the best KB answer |
| `GET /v1/model` | live model version, threshold, embedder |
| `GET /healthz`, `/readyz`, `/metrics` | liveness, readiness (model loaded), Prometheus |

Explanations use occlusion: each word is removed in turn and the query re-scored, so users see which words
pushed towards a human. That reads better than SHAP over 384 embedding dimensions. Latency on a laptop CPU:
p50 31 ms / p95 48 ms without explanation, p50 110 ms with it.

The API follows `models:/escalation-model@champion` and checks the alias every 30 s, so promotion and
rollback go live without a restart. The baked-in `models/champion` is the fallback if the registry is down.
The optional LLM (Ollama, `--profile llm`, or any OpenAI-compatible endpoint) only rephrases KB answers for
queries the model cleared, with a timeout and an extractive fallback. LangSmith tracing turns on when
`LANGSMITH_TRACING`/`LANGSMITH_API_KEY` are set.

### Production hardening (`src/serving/protection.py`, `src/common/resilience.py`)

| Concern | What the API does | Setting |
| --- | --- | --- |
| Abuse / fair use | per-client rate limit (API key, else IP): `429` + `Retry-After` + `X-RateLimit-*` | `RATE_LIMIT=60/minute`, `RATE_LIMIT_STORAGE_URI` (Redis for replicas) |
| Authentication | optional `X-API-Key` on `/v1/*` (constant-time check); admin endpoints use `ADMIN_TOKEN` | `API_KEYS=k1,k2` (empty = open demo) |
| Overload | load shedding: `503` + `Retry-After: 1` once too many requests are in flight; `413` for bodies over 16 KB | `MAX_INFLIGHT=32`, `MAX_BODY_BYTES` |
| Browser security | `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, CSP on the UI, CORS allow-list | `CORS_ORIGINS` |
| Flaky dependencies | retries with exponential backoff + full jitter (transient errors only, `Retry-After` honoured) | `LLM_RETRIES` |
| Dead LLM | circuit breaker: after 3 failures chat answers extractively at once, one trial call every 30 s | `LLM_BREAKER_FAILURES`, `LLM_BREAKER_RESET_S` |
| New model on live traffic | shadow scoring: the challenger scores every request after the response is sent; only agreement is recorded | `SHADOW_MODEL_URI=models:/escalation-model@challenger` |
| Request tracing | OpenTelemetry spans (request, model.predict, model.explain, outgoing calls) to Tempo; `trace_id` in every log line | `OTEL_EXPORTER_OTLP_ENDPOINT=http://alloy:4318` |

Load test with an SLO gate: `pip install -r requirements-dev.txt` then `make load-test API_PORT=8001`
(Locust; fails if p95 > 500 ms or errors > 0.5 %). Measured at 10 users on a laptop: p50 49 ms, p95 210 ms,
0 errors, after pinning torch to one thread per request and sampling shadow traffic (decision D54; before:
p95 600 ms, and 10 s with every request shadowed). Model documentation: [docs/model_card.md](docs/model_card.md).

### Support agent (`src/agent/`)

A LangGraph state machine: the escalation model routes; an escalation opens a ticket (mock helpdesk,
`logs/tickets.jsonl`) with no LLM involved; otherwise the LLM (OpenAI via `.env`, currently `gpt-6-luna` with `LLM_REASONING_EFFORT=none`,
or Ollama / any OpenAI-compatible endpoint) answers using tools: `search_kb`, `lookup_order` (mock order
store) and `create_ticket`. At most 3 tool rounds; if the LLM is off, failing or its circuit is open, the
best KB answer is returned. Metrics: `support_tool_calls_total`, `support_llm_tokens_total`.

**Agent evals** (`tests/evals/agent_golden.yaml`, 21 cases): `python scripts/run_agent_evals.py --mode stub`
(CI, no key) or `make agent-evals` (real LLM + LLM judge). Route accuracy, tool selection, required facts,
groundedness, latency and tokens, with thresholds as a gate. Report: `reports/agent_evals.md`.
Last live run (`gpt-6-luna`): route 1.0, tools 1.0, required facts 0.86, groundedness 1.0, LLM judge 1.0,
p50 3.2 s, gate PASS.

**GPU** (optional): `EMBED_DEVICE=cuda` with the CUDA venv (`uv venv .venv-gpu` then
`uv pip install --python .venv-gpu/Scripts/python.exe --torch-backend auto -r requirements.txt`). Embedding
is 12x faster on the RTX 3050 (`scripts/benchmark_embeddings.py`); CPU stays the default so the committed
metrics reproduce exactly.

**Data and registry safety:** `make version-batches` snapshots the labelled drift batches with DVC;
`make backup` copies the MLflow store and registry (local + compose volume) to `backups/`.

## Observability

`make up` starts API, MLflow, trainer, Prometheus, Alertmanager, Pushgateway, Grafana, Loki and Alloy
(`deploy/compose/README.md`). Grafana (<http://localhost:3000>) has two provisioned dashboards:
**API overview** (request rate, 5xx ratio, p50/p95/p99 latency) and **Model behaviour & closed loop**
(champion version, drift share vs threshold, retraining runs, escalation rate band, probability and
retrieval-score distributions, logs). Alert rules (tested with `promtool test rules`): 5xx ratio, p95
latency SLO, escalation rate outside 15-40 %, LLM fallback rate, `DriftDetected`, `RetrainFailed`, target down.

A third dashboard, **Reliability & SLOs**, tracks two SLOs (99.5 % of `/v1` requests without 5xx; 99 % under
500 ms) with Google-SRE multi-window burn-rate alerts (`deploy/compose/prometheus/slo.yml`, unit-tested with
promtool), plus refused requests (429/401/503/413), the LLM circuit state and shadow-vs-champion agreement.
**Traces** go API/trainer → Alloy (OTLP) → Tempo; in Grafana, a log line's `trace_id` opens its trace and a
span links back to its logs.

## Closed loop: drift → retrain → promote / rollback

```
API prediction log ──► trainer drift job (Evidently, every 60 s) ──► Pushgateway ──► Prometheus
      ▲                                                                                  │ DriftDetected
      │ hot-swap by alias                                                                ▼
MLflow registry ◄── promote / reject ◄── challenger vs champion ◄── retrain ◄── Alertmanager webhook
```

1. **Drift:** `python -m src.monitoring.simulate traffic --url http://localhost:8000` replays test queries rewritten as
   a new SMS-style channel (chat-speak, typos, no placeholders). Evidently compares the last 200
   predictions (retrieval features + predicted probability) with the champion's reference;
   `support_drift_share` goes past 0.5, `DriftDetected` fires, and Alertmanager calls the trainer.
2. **New data:** `python -m src.monitoring.simulate batch` writes a labelled batch from the new channel to
   `data/new_batches/` (labels follow from the intent). Retraining refuses batches that fail validation, and a
   drift alert only starts a retrain when there is a batch the champion hasn't been trained on yet.
3. **Retrain:** the champion's config is refit on train + batches, the threshold re-tuned on val + shifted
   val, and both models scored on the fixed clean test set and the shifted test set. Everything is logged
   as an MLflow run `retrain-<timestamp>`, and the challenger is registered.
4. **Promote or reject:** promoted only if no clean-test metric drops more than 0.005 *and* shifted F1
   improves. The old champion keeps the alias `previous`.
5. **Rollback:** `curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" localhost:8100/rollback` (or
   `python -m src.registry.promote rollback`) swaps `champion` and `previous`. The API follows within 30 s.

Trainer status: `GET localhost:8100/status`; latest Evidently report: `GET localhost:8100/drift/report`.

**With Airflow** (`make up-airflow`, UI <http://127.0.0.1:8088>, login `airflow`/`airflow`): the DAG
`escalation_retrain` owns steps 3-5 as separate tasks: `check_preconditions` → `train_challenger` →
`wait_for_training` → `gate` → promote or `keep_champion` → `verify_serving` (the API really serves the new
version) → `rollback_if_unhealthy`. It runs every 15 minutes (skips unless drift *and* new labels) and on
every `DriftDetected` alert, which the trainer relays through the Airflow REST API. `escalation_rollback`
is a one-click rollback. Without the layer the trainer runs the same loop in-process.
Step-by-step demo script: [docs/demo.md](docs/demo.md).

## CI/CD

| Workflow | Trigger | Does |
| --- | --- | --- |
| `ci.yml` | every PR + push to main | ruff → pytest → **data validation gate** (`dvc repro validate`) → **model evaluation gate** vs the production benchmark from main → register → reproduce check → serve image build + container smoke test + Trivy → gitleaks |
| `deploy.yml` | CI succeeded on main | push `api` + `trainer` images to GHCR; SSH roll-out to the VM when `DEPLOY_*` secrets exist |
| `release.yml` | tag `v*.*.*` | versioned image with SBOM + provenance |

A model or data change that is worse than production fails `ci.yml`, so `deploy.yml` never runs for it.

## Deployment

- **Local / single VM:** `docker compose` (above). Cloud VM runbook with HTTPS (Caddy + sslip.io), sizing and
  free-credit options: [deploy/cloud/README.md](deploy/cloud/README.md).
- **Kubernetes:** kustomize manifests (probes, HPA, PDB, non-root, read-only rootfs, ServiceMonitor) for
  minikube and a production example: [deploy/k8s/README.md](deploy/k8s/README.md).

## Known limits

- Bitext is templated, so escalation is easy in-distribution (F1 0.98). The shifted-channel experiment is
  the more honest measure of robustness.
- Retraining refits the decision layer on a frozen embedder and the train-only KB. That fixes escalation
  under drift (shifted F1 0.725 → 0.848) but not retrieval (shifted intent_hit@1 stays 0.654). Fine-tuning
  the embedder or adding new-channel KB answers is the next step.
- Labels are a rule on the Bitext intent, so they are only as good as Bitext's intent annotation.
- The prediction log stores derived features, not raw text (privacy), so drift is measured on features and
  scores rather than on text.

## Repo layout

```
data/{raw,interim,processed}/   DVC-tracked stage outputs; data/new_batches/ = labelled drift batches
configs/                        schema.yaml (frozen intents, A), labels.yaml (escalation rules R0-R3, B)
params.yaml                     one section per owner; global seed = 42
src/common/                     MLflow/provenance, JSON logs, retries + circuit breaker, tracing
src/data/                       ingest, validate, labels, split, kb                 (DVC stages)
src/training/                   features, model, metrics, baseline, train, evaluate (DVC stages)
src/registry/                   register, champion/challenger policy + rollback, bootstrap
src/monitoring/                 drift (Evidently), drift simulator
src/retraining/                 challenger retraining + gate, trainer service
src/serving/                    FastAPI app, protection, shadow, model store, LLM writer, UI
tests/                          unit/contract tests; tests/load/ Locust
deploy/compose/                 Prometheus (alerts, SLOs), Grafana, Loki, Alloy, Tempo, Alertmanager
deploy/airflow/ deploy/k8s/ deploy/cloud/   Airflow layer, Kubernetes manifests, VM runbook
docs/                           demo script, model card, learning guide
reports/                        validation, EDA, split, baseline/candidate/registered metrics, figures
```
