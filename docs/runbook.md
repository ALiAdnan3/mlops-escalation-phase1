# Runbook (owner: B)

What to check and what to do when something goes wrong. The system map is in
[`docs/architecture.md`](architecture.md); the pipeline in [`docs/ci_cd.md`](ci_cd.md).

```mermaid
flowchart TD
    start(["Something looks wrong"]) --> q1{"Is /health 200?"}
    q1 -- "no / timeout" --> dep["Deploy problem<br/>see 'Roll back a deploy'"]
    q1 -- yes --> q2{"model.version as expected?"}
    q2 -- "no / null" --> mod["Model problem<br/>see 'Roll back a model'"]
    q2 -- yes --> q3{"redis: true?"}
    q3 -- no --> red["Upstash down or env vars missing<br/>service still answers"]
    q3 -- yes --> q4{"/predict decisions look wrong?"}
    q4 -- yes --> can["Run the canary<br/>(below)"]
    q4 -- no --> ok(["Healthy: check Grafana for latency / 5xx"])
```

## Quick checks

```bash
curl -s $APP_URL/health          # {"status":"ok","model":{"version":"5",...},"redis":true,...}
python scripts/smoke_test.py --url $APP_URL --ui                     # the CD smoke test, 6 checks
python scripts/canary.py --url $APP_URL --n 100 --expect-version 5   # model quality on labelled queries
curl -s $APP_URL/drift           # PSI per feature, escalation-rate shift, alert true/false
```

`status: degraded` means either no head is loaded or Redis is unreachable; the `model` and `redis` fields say
which.

## Roll back a deploy (code)

Automatic: `cd.yml` records the deployment production serves before each deploy and restores it if the smoke
test fails (`scripts/vercel_prod.py restore`). By hand:

- **Vercel dashboard:** project → Deployments → the last good production deployment → ⋯ → **Instant
  Rollback** (or **Promote to Production**).
- **From a shell** (needs `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`):
  ```bash
  python scripts/vercel_prod.py current --host escalation-service-five.vercel.app   # what is live now
  python scripts/vercel_prod.py restore --host escalation-service-five.vercel.app --to <deployment id>
  ```

A rollback of the code does not change the model: the head still follows Redis `champion`.

## Roll back a model

Automatic: `retrain.yml` runs `src.rollback` when the canary fails after a promotion. By hand (needs DagsHub
and Upstash credentials in `.env`):

```bash
python -m src.rollback --dry-run                                     # show the plan
python -m src.rollback --reason "why" --out reports/rollback.json    # back to the previous champion
python -m src.rollback --to-version 5 --reason "reset for demo"      # to a specific version
```

It moves the registry alias `champion` and the Redis key `champion`; the service follows within 5 s, no
redeploy. Check with `curl $APP_URL/health`.

## Incidents we have hit, and their fixes

| Symptom | Cause | Fix (already in place) |
| --- | --- | --- |
| `vercel build`: `LAMBDA_SIZE_EXCEEDED` (function over 250 MB) | Python deps (onnxruntime, scikit-learn, scipy) exceed the standard limit | `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` in the Vercel env **and** on the `vercel build` steps; Fluid compute on |
| `NOW_SANDBOX_WORKER_MAX_LAMBDA_SIZE` | the CLI's `VERCEL_ANALYZE_BUILD_OUTPUT` check hard-codes 250 MB | that check was removed; size is reported with `du` |
| `/predict` 503 in the Docker or CI smoke test | the encoder is tracked by DVC and was never pulled | `.github/actions/pull-serving-assets` in `docker`, `serving-py312`, `deploy`, `ghcr` |
| deploy: `ModuleNotFoundError: No module named 'yaml'` | the pull step imported yaml before installing it | same shared action (DVC in its own venv) |
| `Error: File size limit exceeded (100 MB)` on `vercel deploy` | Hobby plan caps CLI uploads at 100 MB; the fp32 encoder was 127 MB | int8 encoder (32 MB); `export_onnx.py --fp16-weights` is a lossless 64 MB alternative |
| smoke test `401 Protected deployment` | it hit the per-deployment URL, which Vercel Deployment Protection covers | repository variable `APP_URL` = the public production URL |
| `vercel rollback`: `User not found (404)` | the CLI looks up the user; the token is team-scoped | `scripts/vercel_prod.py restore` uses project-level API calls |
| smoke test passed against the **previous** deployment | `vercel deploy --prod` returns before the production alias moves | `vercel_prod.py wait-alias` before the smoke test |

## Reset after a drift / retrain demo

- A second retrain on the same data is rejected (same model, no gain). To show a promotion again:
  `python -m src.rollback --to-version 5 --reason "reset for demo"`.
- Drifted rows stay in the 200-row window, so the alert can fire again after the dispatcher's 1 hour cooldown.
  Stop the monitoring stack (`docker compose -f monitoring/docker-compose.yml down`) before the rollback
  drill, or send enough clean traffic to push the drifted rows out.

## Secrets: rotate one

1. Create the new value at the provider (DagsHub, Upstash, OpenAI, Vercel, GitHub PAT).
2. Update it everywhere it is listed in [`docs/ci_cd.md`](ci_cd.md#secrets-and-variables-settings--secrets-and-variables--actions)
   and README → Secrets (GitHub secrets, Vercel env, `monitoring/.env`, your `.env`).
3. Vercel env changes take effect on the next deployment: re-run the last `cd` run, or merge a PR.
4. Revoke the old value.
