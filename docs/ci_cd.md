# CI/CD (owner: B)

```
PR ──> ci.yml: tests · data validation · dvc pull + status + eval gate + ONNX parity · head on Python 3.12
              · serving tests + Vercel bundle · Docker build + smoke · prompt gate (if prompts/ changed)
              └─> report: one PR comment + job summary; fails if any job failed  ← the required check
merge to main ──> cd.yml: ci.yml again ──> deploy: vercel build --prod → vercel deploy --prebuilt --prod → smoke test
                                      └─> ghcr:   docker build → smoke test → push ghcr.io/<owner>/<repo>-serve
```

Vercel's Git auto-deploy is off (`vercel.json`: `"git": {"deploymentEnabled": false}`; `"framework": "fastapi"`
is pinned there too, because a project created with the CLI has the preset "Other" and would build static files only), so production only
changes through `cd.yml`, after every CI job has passed.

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
| `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` | secret | `cd` deploy, `serving-py312` build check |
| `OPENAI_API_KEY` | secret | `prompt-gate` |
| `VERCEL_AUTOMATION_BYPASS_SECRET` | secret, optional | smoke test, only if Deployment Protection covers the URL |
| `APP_URL` | variable | production URL for the CD smoke test, e.g. `https://<project>.vercel.app` |
| `LLM_MODEL` | variable | `prompt-gate` |
| `LLM_REASONING_EFFORT` | variable, optional | `prompt-gate`; `none` for reasoning models (gpt-5-nano, gpt-6-luna), unset for gpt-4o-mini |

Runtime settings (`UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `METRICS_TOKEN`,
`LLM_PROVIDER`, `OPENAI_API_KEY`, `LLM_MODEL`, `LLM_REASONING_EFFORT`) live in the Vercel project's environment variables, never in
the repo or the image. PRs from forks get no secrets, so work on branches of this repository.

## Branch protection

Once the real gate and parity check have merged (no more `STUB`), protect `main`: require a pull request with
one approval and require the status check **`report`** (it depends on every other CI job).

## Run the pieces locally

```bash
python -m pytest -q                                          # tests
python scripts/vercel_bundle.py --out build/vercel           # what Vercel would get
docker build -f Dockerfile.serve -t escalation-serve .       # the container
docker run --rm -p 8000:8000 escalation-serve
python scripts/smoke_test.py --url http://localhost:8000     # same smoke test as CI/CD
```
