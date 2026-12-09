# CI/CD (owner: B)

```mermaid
flowchart LR
    pr["PR"] --> ci["ci.yml<br/>tests · data validation · gate + parity · head on 3.12<br/>serving + Vercel build · Docker + smoke · prompt gate"]
    ci --> report{"report<br/>(required check)"}
    report -- "green + 1 approval" --> main["merge to main"]
    main --> cd["cd.yml: ci.yml again"]
    cd --> deploy["deploy: Vercel<br/>(details below)"]
    cd --> ghcr["ghcr: docker build, smoke test,<br/>push to GHCR"]
```

Vercel's Git auto-deploy is off (`vercel.json`: `"git": {"deploymentEnabled": false}`; `"framework": "fastapi"`
is pinned there too, because a project created with the CLI has the preset "Other" and would build static files only), so production only
changes through `cd.yml`, after every CI job has passed.

## The deploy job, step by step

```mermaid
sequenceDiagram
    autonumber
    participant J as cd.yml deploy
    participant V as Vercel API
    participant U as APP_URL (production)
    J->>V: vercel_prod.py current: which deployment serves production? (the rollback target)
    J->>J: pull-serving-assets (encoder, tokenizer), vercel_bundle.py
    J->>V: vercel build --prod, vercel deploy --prebuilt --prod
    loop up to 3 minutes
        J->>V: vercel_prod.py wait-alias: does APP_URL point to the new deployment yet?
    end
    J->>U: smoke_test.py (health, predict, 422, reply, metrics 401, UI)
    alt smoke test fails
        J->>V: vercel_prod.py restore: REST promote, else CLI rollback, else alias assignment
        J->>U: verify APP_URL serves the recorded deployment again
    end
```

- **Why wait for the alias:** `vercel deploy --prod` can return before the production URL moves; a smoke
  test straight after it can pass against the previous deployment.
- **Why not `vercel rollback`:** with the team-scoped token it fails with `User not found (404)` (it looks up
  the user). `scripts/vercel_prod.py` only makes project-level API calls, and never prints the token.
- **If recording the rollback target fails,** the deploy still goes ahead (with a warning); only the automatic
  rollback is unavailable for that run. PR CI (`serving-py312`) runs `vercel_prod.py current` read-only, so a
  token or scope problem shows up before merge.
- **Function size:** the Python dependencies exceed Vercel's standard 250 MB function limit, so
  `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` is set both in the Vercel project env and on the `vercel build` steps
  (the builder reads it from its own environment), with Fluid compute on. The upload itself must stay under
  100 MB on the Hobby plan, which the 32 MB int8 encoder does.

## What each CI job proves

| Job | Checks |
| --- | --- |
| `tests` | all unit and contract tests, Python 3.11, exact versions from `requirements.lock`, CPU-only torch |
| `data-validation` | re-downloads the pinned dataset and runs `src.ingest` + `src.validate` from scratch |
| `gate` | `dvc pull`; `dvc status` must be clean (code/params/data match `dvc.lock`); `python -m src.gate` against `benchmarks/production.json`; `python scripts/check_parity.py` |
| `head-py312` | the registered head loads on Python 3.12 with `serving/requirements.txt` and gives identical decisions and probabilities (within 1e-6) to Python 3.11 (`scripts/check_head_load.py`) |
| `serving-py312` | serving tests on the deploy Python; assembles the Vercel bundle; runs `vercel build` (no deploy) when the Vercel secrets exist, to measure the function size |
| `docker` | builds `Dockerfile.serve`, runs it, `scripts/smoke_test.py` against it |
| `prompt-gate` | only when `prompts/`, `serving/reply.py` or `src/prompt_gate.py` change: `python -m src.prompt_gate` (see `docs/prompt_gate.md`) |

A stub gate or parity check (prints `STUB`) is shown as ⚠️ in the report, never as a plain green pass.

## Why the deploy uses a separate bundle directory

The repo root has the training `requirements.txt` (torch, DVC, MLflow). Vercel installs whatever dependency
file it finds, which would exceed the 500 MB Python limit. `scripts/vercel_bundle.py` copies only the service
(`serving/`, `src/*.py`, `configs/`, `prompts/`, `params.yaml`, `public/`, `vercel.json`) into `build/vercel/`
and writes a `pyproject.toml` whose dependencies are `serving/requirements.txt`, Python `==3.12.*`, entrypoint
`serving.app:app`. `public/` is served by Vercel's CDN at `/`, the API by the function, on the same origin.

## Secrets and variables (Settings → Secrets and variables → Actions)

| Name | Kind | Used by |
| --- | --- | --- |
| `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN` | secret | `gate` (dvc pull), `cd` (serving assets), later `retrain.yml` |
| `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` | secret | `cd` deploy and rollback (`scripts/vercel_prod.py`), `serving-py312` build + API check |
| `OPENAI_API_KEY` | secret | `prompt-gate` |
| `VERCEL_AUTOMATION_BYPASS_SECRET` | secret, optional | smoke test, only if Deployment Protection covers the URL |
| `APP_URL` | variable | production URL for the CD smoke test, e.g. `https://<project>.vercel.app` |
| `LLM_MODEL` | variable | `prompt-gate` |
| `LLM_REASONING_EFFORT` | variable, optional | `prompt-gate`; `none` for reasoning models (gpt-5-nano, gpt-6-luna), unset for gpt-4o-mini |

Runtime settings (`UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `METRICS_TOKEN`,
`LLM_PROVIDER`, `OPENAI_API_KEY`, `LLM_MODEL`, `LLM_REASONING_EFFORT`, and for optional LLM tracing
`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`) live in the Vercel project's environment variables, never in
the repo or the image. PRs from forks get no secrets, so work on branches of this repository.

## Branch protection

Active on `main`: a pull request with one approval, and the status check **`report`** (it depends on every
other CI job). An author cannot approve their own PR, so another member approves.

## Run the pieces locally

```bash
python -m pytest -q                                          # tests
python scripts/vercel_bundle.py --out build/vercel           # what Vercel would get
docker build -f Dockerfile.serve -t escalation-serve .       # the container
docker run --rm -p 8000:8000 escalation-serve
python scripts/smoke_test.py --url http://localhost:8000     # same smoke test as CI/CD
```

When something breaks: [`docs/runbook.md`](runbook.md). The whole system: [`docs/architecture.md`](architecture.md).
