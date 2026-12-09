# mlops-escalation-phase1

Phase 1 of an autonomous customer-support system: given a customer query and a knowledge base of
support answers, **retrieve** the best answers and **predict whether to escalate** to a human.
Phase 1 proves the ML pipeline is versioned, leak-free and reproducible; Phase 2 (below) serves it
and keeps it healthy in production.

Pipeline (DVC): `ingest → validate → split → build_kb → baseline → features → train → evaluate → register`,
plus `simulate_drift` (drifted copies of val and test for the retraining loop).

## Documentation

| Doc | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | diagrams of the whole system: request path, model lifecycle, drift → retrain → rollback loop, CI/CD, failure modes |
| [End-to-end run](docs/e2e_run.md) | step-by-step demo: canary, monitoring, drift alert, retrain loop, rollback drill, LLM traces |
| [Runbook](docs/runbook.md) | what to do when something breaks; every incident fixed so far |
| [CI/CD](docs/ci_cd.md) | every CI job, the deploy job step by step, secrets, branch protection |
| [Monitoring](monitoring/README.md) | Prometheus, Alertmanager, Grafana, the drift-alert dispatcher |
| [Model](docs/model.md) | the model, its numbers, registry, retraining and promotion |
| [Contracts](docs/contracts.md) | API shapes, Redis keys, who owns which file |
| [Prompt gate](docs/prompt_gate.md) | the 30-case gate for the LLM reply prompt |

## Quick start

```bash
git clone https://github.com/ALiAdnan3/mlops-escalation-phase1.git
cd mlops-escalation-phase1
python -m venv .venv            # Python 3.11
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock   # exact versions (requirements.txt = top-level pins)
dvc repro                          # rebuilds everything; ingest downloads from Hugging Face, no account needed
pytest
```

## Data

- **Source:** [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
  pinned to commit `430d1a89bd93bd1fa23c16f29dd53e73f0087443` (`params.yaml → ingest.hf_revision`).
- **Verified contents:** 26,872 rows, 27 intents, 11 categories (frozen in `configs/schema.yaml`).
- `data/raw/bitext.parquet` is the untouched download; `data/interim/validated.parquet` adds a stable
  integer `row_id` (row position in the pinned raw file).

## Validation gate (`validate` stage)

`src/validate.py` runs a Pandera schema and exits non-zero on any failure, so `dvc repro` stops before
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

**Split** (`split` stage, `src/split.py`). Bitext queries are templated, so near-identical twins exist
("i want assistance canceling order" / "i need assistance canceling order"); a random row split would leak
15.5% of test queries as exact copies of train queries. Instead:
1. normalise queries (lowercase, drop `{{placeholders}}`, digits, punctuation);
2. within each intent, link queries whose TF-IDF character n-gram cosine is >= 0.85 and take connected
   components as `group_id` (threshold justified in `reports/eda.md`);
3. assign whole groups to train/val/test (70/15/15) with a greedy per-intent fill, so every intent and the
   positive rate (26.0%) are balanced in every split.

**KB** (`build_kb` stage, `src/kb.py`): response texts of **train rows only**, R3 intents removed (so those
queries have no answer and should escalate), de-duplicated, capped at 50 per intent: 1,200 entries.

**Leakage evidence** (`pytest tests/test_split.py`): no `group_id` shared across splits; no identical
normalised query across splits; no same-intent pair with similarity >= 0.85 across splits; every KB entry is a
train row; no R3 intent in the KB; labels equal the YAML rules; balanced shares; same seed gives identical files.

**Baseline, run #0** (`baseline` stage, `src/baseline.py`): BM25 over the KB; escalate if the query contains
an explicit human/complaint keyword or the top-1 BM25 score per query token is below tau (tuned on val only).
Metrics (shared code in `src/metrics.py`): intent_hit_at_1/5 and MRR on in-KB queries; escalation precision,
recall, F1, PR-AUC on all queries. Written to `reports/baseline_metrics.json` and logged to MLflow as `baseline-bm25`.

**MLflow credentials.** Runs go to DagsHub when `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` are set (environment or
a git-ignored `.env`, see `.env.example`). Without them the stage logs to a local `sqlite:///mlflow.db`, so
graders can run `dvc repro` with no account. All team runs used for submission must be on DagsHub.

## Features, model, evaluation and registry (Member C)

| Stage | Code | What it does |
| --- | --- | --- |
| `features` | `src/features.py` | Embeds queries and KB responses with two pinned sentence-transformer models (revisions in `params.yaml`); writes `reports/retrieval_metrics.json` (intent hit@k, MRR vs the BM25 baseline). |
| `train` | `src/train.py`, `src/modeling.py` | 34 candidates, one MLflow run each (`v2-...`): TF-IDF + logistic regression, and retrieval-feature models (top-k cosine features, optionally + the query embedding) with logistic regression or gradient boosting. Champion = best **val** F1; threshold tuned on val only. |
| `evaluate` | `src/evaluate.py` | Scores the champion on **test, once**. Writes `reports/registered_metrics.json`, `reports/comparison.md` (baseline vs v1 text model vs champion), PR curve and confusion matrix. |
| `register` | `src/register.py` | Registers the champion as MLflow pyfunc `escalation-model` (Staging + alias `champion`) and checks it round-trips from the registry. Input: DataFrame with a `query` column; output 1 = escalate. |

**Leakage rules.** The KB holds train responses only. When features are built for a train query, KB entries
from the query's own near-duplicate group are masked (`train.retrieval.loo_mask: group`), so train features
look like val/test ones. Val selects the model and the threshold; test is read only by `evaluate`.

**Note on the labels.** Labels are a deterministic function of the Bitext intent, so a text-only model can
score very high. The comparison table reports the text model next to the retrieval-feature models rather
than hiding this; see `reports/comparison.md` and `reports/sweep_results.csv`.

## One-command reproduction (Docker)

```bash
docker build -t escalation-phase1 .      # CPU image; installs the lock, bakes the pinned embedding models
docker run --rm escalation-phase1        # dvc repro --force, then compares the metrics with the committed ones
```

`python -m src.reproduce` re-runs every stage and compares `reports/registered_metrics.json` with the
committed version (absolute tolerance 1e-3, exit code 0 = reproduced). Without DagsHub credentials MLflow
logs to a local sqlite file inside the container; add `--env-file .env` to log to DagsHub instead. The run
downloads the dataset from Hugging Face (network needed) and takes roughly 30 to 60 minutes on CPU. Without
Docker: set up the venv as in Quick start, then `python -m src.reproduce`.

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

## Phase 2: serving and operations

Phase 2 puts the registered model behind a web app and adds the loop that keeps it healthy: an
evaluation-gated CI/CD pipeline, monitoring with alerts, drift-triggered retraining, a post-promotion canary
and automatic rollback.

```
 browser ── public/ (static UI, Vercel CDN)
    │
    ▼  same origin
 Vercel Python function: serving.app (FastAPI)
    ├─ query encoder: bge-small as int8 ONNX (no torch at serving time)
    ├─ head of the `champion` registry version (MLflow on DagsHub), reloaded when Redis `champion` changes
    ├─ KB retrieval + escalation decision, explanations, mock order tools (serving/tools.py)
    ├─ reply: grounded template, optional OpenAI polish with fallbacks and cost caps (serving/reply.py)
    └─ Upstash Redis: champion pointer, metrics, LLM caps, feedback, recent requests for drift
    │
    ▼  GET /metrics (bearer token)
 Prometheus ─ alert rules ─► Alertmanager ─► dispatcher ─► GitHub repository_dispatch "drift-alert"
    │                                                          │
 Grafana dashboard                                  retrain.yml: retrain → promote if better → canary
                                                                 → rollback if the canary fails
```

Diagrams of every part (request path, model lifecycle, drift loop, deploy pipeline, failure modes):
[`docs/architecture.md`](docs/architecture.md). When something breaks: [`docs/runbook.md`](docs/runbook.md).

### API (full shapes in `docs/contracts.md`)

| Route | Purpose |
| --- | --- |
| `POST /predict` | `{"query"}` → escalate decision, probability, intent, top KB matches, model version |
| `POST /reply` | `{"query", "fields"}` → prediction + customer reply (`reply_path` template or llm, `fallback_reason`) + tool result |
| `POST /explain` | how much each word moved the probability (occlusion) |
| `POST /feedback` | the user marks a decision right or wrong (stored; retraining uses simulated feedback, see `docs/model.md`) |
| `GET /health` | status, model version, data version |
| `GET /metrics` | Prometheus text; needs `Authorization: Bearer $METRICS_TOKEN` |
| `GET /drift` | PSI per feature and escalation-rate shift over the last 200 requests |

### Model, registry and drift

Details and numbers: `docs/model.md`.

- **Production model:** `escalation-model` v5, test F1 0.982 (BM25 baseline 0.463).
- **Serving encoder:** int8 ONNX, 32 MB. CI checks it against the training path: same decision on at least
  99.5% of val queries and test quality within the benchmark tolerances. Probability differences are reported,
  not gated.
- **Drift:** alert when 2 or more features have PSI > 0.2 or the escalation rate moves more than 10 points.
- **Promotion:** a retrained challenger replaces the champion only if clean-test F1 and recall R2 hold and
  drifted-test F1 improves by at least 0.01.
- **Switching models:** promotion and rollback move the registry alias and the Redis `champion` key; the
  service follows within 5 s, without a redeploy.

### Run it

```bash
cp .env.example .env                 # fill in what you have; every key is explained in the file
pip install -r requirements-dev.txt  # serving deps + test tools (Python 3.12 matches production)

uvicorn serving.stub_server:app --port 8000      # fake scores, in-memory Redis: UI work without accounts
dvc pull serving/assets/encoder.onnx serving/assets/tokenizer.json   # needed by the real service and the image
uvicorn serving.app:app --port 8000              # the real service (needs DagsHub + Upstash in .env)
python -m http.server 5173 -d public             # UI at http://localhost:5173, talks to :8000

docker build -f Dockerfile.serve -t escalation-serve .          # the same service as a container
docker run --rm --env-file .env -p 8000:8000 escalation-serve
python scripts/smoke_test.py --url http://localhost:8000        # the checks CI/CD runs after a deploy
```

Production deploys happen only through `cd.yml` (push to `main` after CI passes): it assembles a minimal
bundle (`scripts/vercel_bundle.py`), deploys it to Vercel, waits until the production URL serves the new
deployment, smoke-tests it and restores the previous deployment if the smoke test fails. The container image is also pushed to GHCR. Details: `docs/ci_cd.md`.

### Gates

| Gate | Where | Blocks |
| --- | --- | --- |
| Unit, contract and data-validation tests | `ci.yml` on every PR | merge |
| Model gate: candidate vs `benchmarks/production.json`, `dvc status` clean, ONNX/PyTorch parity, head loads on Python 3.12 | `ci.yml` | merge |
| Promotion rule: challenger vs champion on clean and drifted test | `retrain.yml` (`src/promote.py`) | the promotion |
| Container builds and passes the smoke test | `ci.yml` | merge |
| Prompt gate: 30 fixed cases, no invented facts, tool facts kept, hand-off on escalations | `ci.yml` when the prompt or reply code changes, weekly in `prompt-gate.yml` (`docs/prompt_gate.md`) | merge |
| Post-deploy smoke test | `cd.yml` | the deploy (automatic Vercel rollback) |
| Canary: 100 labelled queries against the live service | `retrain.yml` after a promotion | the promotion (automatic model rollback) |

Results of every CI job are summarised in one PR comment.

### Monitoring and drills

```bash
cp monitoring/.env.example monitoring/.env    # APP_HOST, METRICS_TOKEN
docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env up -d
# Grafana http://localhost:3000, Prometheus :9090, Alertmanager :9093 (monitoring/README.md)

python scripts/simulate_traffic.py --url $APP_URL --scenario mixed --n 300 --rate 5   # drift -> alert
python scripts/canary.py --url $APP_URL --n 100 --expect-version 5
python -m src.rollback --dry-run                                                     # plan only
python -m src.retrain --batch data/drift/feedback_train.parquet --out reports/retrain.json --dry-run
python -m src.promote --out reports/promotion.json --dry-run                         # needs a challenger
```

The full loop runs in GitHub Actions: drift alert → `retrain.yml` → retrain → promote → canary → rollback if
the canary fails. The rollback drill (Actions → retrain → Run workflow with `drill_bad_version`, currently `6`,
registered by `src/weak_model.py`) forces a weak
version into production, lets the canary catch it and restores the previous champion; that run ends red on
purpose. A rollback only moves the registry alias and the Redis `champion` key, so the service switches heads
within 5 s, without a redeploy.

### Secrets (names only; values never go in the repo, the image or a log)

| Where | Names |
| --- | --- |
| GitHub Actions secrets | `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `OPENAI_API_KEY`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`, `VERCEL_AUTOMATION_BYPASS_SECRET` (optional) |
| GitHub Actions variables | `APP_URL`, `LLM_MODEL`, `LLM_REASONING_EFFORT` (reasoning models only) |
| Vercel project env | `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN`, `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `METRICS_TOKEN`, `LLM_PROVIDER`, `OPENAI_API_KEY`, `LLM_MODEL`, `LLM_REASONING_EFFORT`; optional LLM tracing: `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` |
| `monitoring/.env` (local) | `APP_HOST`, `METRICS_TOKEN`, `GRAFANA_ADMIN_PASSWORD`, `GH_DISPATCH_PAT` (fine-grained, this repo, Contents: write, to send `drift-alert`) |
| `.env` (local, git-ignored) | everything above that you need locally; template in `.env.example` |

## Repo layout

```
data/{raw,interim,processed}/   DVC-tracked stage outputs
configs/schema.yaml             frozen intents/categories (A)
configs/labels.yaml             frozen escalation rules R0-R3 (B)
params.yaml                     one section per owner; global seed = 42
src/                            one script per pipeline stage
tests/                          schema, leakage, label, pipeline tests
reports/                        validation.json, eda.md, split_report.json, baseline_metrics.json
serving/                        FastAPI service (C: app, head, encoder, drift; B: reply, tools, telemetry)
public/                         static UI (B)
prompts/                        versioned reply prompt + prompt-gate case set (B)
scripts/                        smoke test, canary, traffic replay, Vercel bundle, CI report (B);
                                ONNX export, parity check, drift reference and drifted data (C)
benchmarks/                     production metrics the eval gate compares against (C)
monitoring/                     Prometheus, Alertmanager, Grafana, drift dispatcher (B)
.github/workflows/              ci.yml, cd.yml, retrain.yml, prompt-gate.yml, monitoring.yml
docs/                           contracts.md, model.md, ci_cd.md, prompt_gate.md
```
