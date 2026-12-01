# How this project was built: the workflow, step by step

This is the *working process* behind the repo: what was done in which order, why at that moment, how
each step was checked, and what went wrong. The concepts themselves are in the learning guide
(`docs/learning/`); every decision with its alternatives is in `ARCHITECTURE_AND_DECISIONS.md` (D1-D58).
Read this to learn *how* ML engineering work moves forward, and use section 4 to redo it yourself.

---

## 1. The loop every piece of work went through

```
understand -> plan + research -> small change -> test -> review -> verify for real -> record -> commit
     ^                                                                                    |
     +------------------------------ next piece of work ----------------------------------+
```

| Step | What it means in practice | Where it shows up |
| --- | --- | --- |
| Understand | Read the existing code, the brief and the team split *before* proposing anything | section 1 of the decisions doc |
| Plan + research | Write the plan down; check every tool choice is current (versions, deprecations, EOL dates) | decisions table + research log with links |
| Small change | One concern per change: a stage, a service, a fix | one commit per task |
| Test | Unit/contract tests next to the code; run the whole suite each time | `tests/`, `pytest -q` |
| Review | A second pair of eyes that only looks for bugs (here: an independent reviewer pass) | review rows in the progress log |
| Verify for real | Run it: the pipeline, the Docker stack, the load test, the DAG. Tests pass in isolation; systems fail at the joins | progress log "verified live" rows |
| Record | Decision (what, alternatives, why), result numbers, lessons | decisions doc, work log |
| Commit | Small, described commits on a working branch; `main` only gets reviewed work | `git log` |

Habits that mattered most:
- **Write the plan before the code.** The decisions doc existed before the first line of the model code;
  it froze the interface (metric names, env vars, ports) so pieces could be built in parallel.
- **Measure, then believe.** Several "obviously fine" things failed when run: a drift test that flagged
  clean data, a load test that missed its SLO by 20x, an empty SLI series.
- **Prove refactors change nothing.** After moving every module, the pipeline was re-run and its
  metrics compared with the committed ones (`scripts/reproduce_check.py`).
- **Keep secrets out from the start.** `.env` git-ignored, ports on 127.0.0.1, hashed queries in logs.

---

## 2. The phases, in order

Each phase lists the goal, what was done, why it came at that point, how it was verified, and what broke.

### Phase 0: Orientation
- **Did:** read the repo (members A and B had built ingest, validation, split, KB, baseline), the work
  division and the TA brief; created a working branch `rough-dev`; wrote `ARCHITECTURE_AND_DECISIONS.md`
  with goal, current state, target architecture and roadmap.
- **Why first:** you can't plan changes to code you haven't read, and existing work must be preserved.
- **Checked:** `pytest` (40 tests passed) and `dvc status` (up to date) before touching anything.

### Phase 1: Tooling and contracts
- **Did:** ruff config, Makefile, pre-commit, `.env.example`; an *interface contract* (endpoint
  shapes, Prometheus metric names, env vars, compose ports).
- **Why now:** cheap, and it keeps everything after it consistent. Dashboards depend on metric names, so
  they were fixed before either side was written.
- **Broke:** ruff found 6 issues in existing code. These were fixed minimally, or ignored per file where an
  edit would have changed a DVC stage hash for a cosmetic reason.

### Phase 2: Finish the ML pipeline (train → evaluate → register)
- **Did:** shared MLflow helpers; features (retrieval scores + query embedding) with an on-disk
  embedding cache; a 16-configuration sweep picked on validation F1; threshold tuned on validation; test
  scored once; an evaluation gate against the baseline and the production benchmark; registration with
  aliases.
- **Result:** test F1 0.981 vs baseline 0.463, PR-AUC 0.999.
- **Why this order:** serving and monitoring need a registered model to exist.
- **Broke:** `dvc repro` ran the system Python (missing packages) → put the venv first on PATH. A `plots`
  entry pointed at a Markdown file → moved to `outs`.

### Phase 3: Serving (API + UI)
- **Did:** FastAPI with versioned routes, readiness vs liveness, a model store that hot-swaps when the
  registry alias moves, word-occlusion explanations, a one-page UI, LLM answer writer with fallback.
- **Checked:** contract tests; real latency p50 31 ms. (`localhost` on Windows added ~200 ms through IPv6
  fallback, so 127.0.0.1 is used everywhere.)

### Phase 4: Observability
- **Did:** Prometheus, Grafana (provisioned dashboards), Loki + Alloy for logs (Promtail had reached end
  of life, found during research), Alertmanager, alert rules with `promtool` unit tests.
- **Broke:** Loki crash-looped (`permission denied` on a root-owned volume) → a one-shot `loki-init`
  container fixes ownership.

### Phase 5: The closed loop (drift → retrain → promote / rollback)
- **Did:** a drift simulator (SMS-style text), Evidently drift on the prediction log, Pushgateway →
  Prometheus alert → Alertmanager webhook → trainer → retrain → champion/challenger gate → alias move →
  API hot-swap; rollback by swapping aliases.
- **Checked live:** clean traffic drift 0.0, shifted 1.0; v2 promoted (shifted F1 0.725 → 0.851, clean
  unchanged); v3 in 49 s; rollback v3 → v2 → v3 with the API following each time.
- **Broke, and the lessons:**
  - Evidently's default test flagged *clean* windows as drift → measured, switched to K-S.
  - Pushgateway groups per model version left stale "drift" series → one group per job.
  - The first alert was lost because the trainer container was recreated while handling it → log
    every webhook, replay through Alertmanager.
  - Persistent drift would retrain forever on the same data → retrain only when an unseen labelled batch exists.

### Phase 6: Delivery
- **Did:** multi-target Dockerfile (reproduce / serve / trainer, non-root, health check), compose stack,
  CI with gates in order of cost, deploy and release workflows, Kubernetes manifests, a single-VM
  runbook with Caddy HTTPS.

### Phase 7: Independent review #1
- **Did:** a reviewer looked only for bugs; 11 findings, 10 fixed with regression tests.
- **Examples:** a tag that crashed float parsing, uppercase image names GHCR rejects, a deploy that a fork
  PR could trigger, secrets that would have reached LangSmith, ports open on all interfaces.
- **Lesson:** the author's tests rarely cover the author's blind spots.

### Phase 8: Orchestration with Airflow
- **Did:** an Airflow 3.4 DAG owning the retrain (check → train → wait → gate → promote/keep → verify);
  the trainer relays alerts to Airflow's REST API; the gate split out as its own step.
- **Checked live:** an alert run skipped correctly (no new data); a manual run trained, gated, promoted
  v4 and verified the API served it.

### Phase 9: Reorganising `src/`
- **Did:** 25 flat modules → packages by lifecycle stage, with `git mv` (history kept) and a script that
  rewrote every import, DVC command, Dockerfile and doc reference.
- **Checked:** `dvc repro` + `reproduce_check.py`: identical metrics. Only MLflow run ids changed, and
  those report files were restored so the commit shows no fake result changes.

### Phase 10: Production hardening
- **Did:** researched what production ML services use, then added rate limiting, API keys, load shedding,
  security headers, retries with backoff + jitter, a circuit breaker, shadow scoring, OpenTelemetry
  tracing to Tempo, SLO burn-rate alerts, a reliability dashboard, a Locust load test, a coverage floor,
  Dependabot and a model card. Each came with tests.

### Phase 11: Independent review #2
- **Found 7 important bugs:**
  - the DAG would roll back a *healthy* model whenever training failed (a trigger-rule subtlety);
  - anyone could bypass the rate limit by sending made-up API keys;
  - chunked uploads skipped the size limit;
  - a cancelled LLM call could wedge the circuit breaker;
  - behind the proxy all users shared one rate-limit budget;
  - plus two more.
- **Fixed:** all of them, with tests.

### Phase 12: Live verification
- **Found:**
  - With zero errors the SLI series was *empty* (not 0), so the error-budget panel went blank when all
    was well → `or vector(0)` plus a `promtool` test.
  - The load test failed its SLO: p95 **10 s**. Removing shadow scoring → 600 ms; pinning PyTorch to one
    thread per request → **p50 49 ms, p95 210 ms**.
- **Lesson:** a concurrency bug invisible to single requests and unit tests.

### Phase 13: Agent, evals, GPU, data safety
- **Did:**
  - a LangGraph agent with tools, which the proposal had promised;
  - a 21-case golden-set eval with a CI gate;
  - a GPU option (12x faster embeddings, CPU kept as the reproducible default);
  - DVC-versioned drift batches and registry backups.
- **Why last:** the agent sits on top of everything else (model, serving, resilience, tracing), so it was
  cheapest to add once those existed.

### Phase 14: Push and CI
- **Did:**
  - scanned all 34 commits for secrets (gitleaks);
  - pushed the working branch only (no PR, no merge, nothing on `main`);
  - let CI run on that branch's pushes, read each failure, fixed it, and pushed again.
- **Run 1:** 5 of 6 jobs green; the pipeline retrained the model on Linux and the reproducibility check
  failed. Test F1 was 0.9828 on Linux vs 0.9810 committed from Windows. Different CPU math libraries change
  the embeddings in the last float digits, and the gradient-boosted trees bin features from the data, so a
  few borderline cases flip. The keyword baseline, which has no floating-point model, matched exactly.
  Fix (D59): exact match per platform, headline quality within 0.01 across platforms.
- **Run 2:** the pipeline was green, but the Docker job couldn't even start, because
  `aquasecurity/trivy-action@0.33.1` no longer existed. In March 2026 attackers had force-pushed that
  action's version tags to credential-stealing code, and the clean-up deleted the old tags. Fix (D60):
  pin third-party actions to full commit SHAs, which can't be moved.
- **Run 3:** all 7 jobs green: lint, tests (coverage floor), secret scan, monitoring-config tests,
  DAG import check, the pipeline (data gate, training, model gate, cross-platform reproduce check, agent
  eval gate) and the Docker build with smoke test and Trivy image scan.
- **Lessons:**
  - Running CI on a *different machine* is a test in itself: it found a reproducibility assumption that
    held only on the developer's laptop.
  - Anything that runs with your CI secrets is a dependency: pin it as tightly as your Python packages.
  - Read the failing step's log before changing anything; both fixes came straight from it.

### Phase 15: Keys and the first live agent eval
- **Did:**
  - checked the pasted keys without printing them: one tiny authenticated call per service
    (OpenAI, LangSmith, Hugging Face);
  - ran the agent evals against the real LLM for the first time.
- **First run:** routing 1.0 but tool selection 0.0, and the circuit breaker opened. The model had been
  switched to `gpt-5.6-luna`, which rejects `reasoning_effort=minimal`, and on Chat Completions rejects
  function tools together with *any* reasoning effort. Every agent call got a 400 and fell back to the
  extractive answer. That's the fallback working as designed, which is exactly why the eval caught it and
  the UI wouldn't have.
- **Fix (D61):** `LLM_REASONING_EFFORT=none` in `.env`. No code change.
- **Second run:** gate PASS: route 1.0, tools 1.0, required facts 0.93, groundedness 0.93, LLM judge 1.0,
  p50 3.2 s, about 29k tokens for 21 cases.
- **Model switched again to `gpt-6-luna`:** first a single tool-calling request per reasoning setting
  (same rule: tools only with `none`), then the full eval: PASS, groundedness 1.0, required facts 0.86,
  p50 3.2 s, 28k tokens.
- **Lessons:**
  - A model swap is a deployment: the same request can be valid for one model and a 400 for the next.
    Run the eval set before trusting it.
  - Fallbacks hide failures from users, so you need evals and metrics (`support_llm_requests_total`,
    the circuit-state gauge) to see them.
  - Reproduce the exact failing request in isolation; the API's error message named the fix.

---

## 3. Why the order worked

```
contracts -> model -> serving -> observability -> closed loop -> delivery -> review
          -> orchestration -> refactor -> hardening -> review -> live verification -> agent
```

- Things that others depend on come first (contracts, the model, metric names).
- Each layer was verified before the next one leaned on it.
- Refactors happened only once tests and a reproduce check could prove they changed nothing.
- Reviews came *after* a body of work and *before* building more on top of it.

---

## 4. Reproduce it yourself (from a fresh clone)

```bash
# 1. environment (Python 3.11, uv)
uv venv .venv --python 3.11 && uv pip install --python .venv/Scripts/python.exe -r requirements.lock
cp .env.example .env                       # local-only settings; keys optional
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db

# 2. the ML pipeline, end to end, and proof it matches the committed results
dvc repro -f && python scripts/reproduce_check.py
pytest -q --cov=src                        # unit + contract tests, coverage floor

# 3. the running system (API on 8001 if 8000 is taken)
API_PORT=8001 docker compose up -d --build
open http://127.0.0.1:8001  (UI)   http://127.0.0.1:3000  (Grafana)   http://127.0.0.1:5000  (MLflow)

# 4. the closed loop
python -m src.monitoring.simulate batch                          # labelled data from the "new channel"
python -m src.monitoring.simulate traffic --url http://127.0.0.1:8001   # shifted traffic -> drift alert
curl -s http://127.0.0.1:8100/status                             # trainer: drift, retrain, aliases

# 5. orchestration (optional layer)
docker compose -f docker-compose.yml -f deploy/airflow/docker-compose.airflow.yml up -d   # UI :8088

# 6. quality gates you can run locally
locust -f tests/load/locustfile.py --host http://127.0.0.1:8001 --headless -u 10 -r 5 -t 40s
python scripts/run_agent_evals.py --mode stub          # or --mode live --judge with OPENAI_API_KEY
docker run --rm -v "$PWD/deploy/compose/prometheus:/p" -w /p --entrypoint promtool prom/prometheus:v3.9.1 test rules alerts_test.yml slo_test.yml

# 7. safety
python scripts/backup_mlflow.py && dvc add data/new_batches
```

## 5. Lessons worth keeping

1. Write decisions down with their alternatives; the "why" is what you forget first.
2. Research versions every time: tools you know may be deprecated (MLflow stages, Promtail).
3. Make every gate automatic (data validation, model gate, rule tests, eval gate, load-test SLO).
4. Make retries and triggers idempotent: alerts repeat, networks time out after the work was done.
5. Fail safe: fallbacks for the LLM, rollback after a failed check, refuse load rather than collapse.
6. Verify in the real environment; most bugs here lived between components, not inside them.
7. Get independent review before building on top of new code.
8. Treat a model or config swap like a code change: run the evals first.
