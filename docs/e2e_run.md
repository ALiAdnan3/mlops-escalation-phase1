# End-to-end run (task 4): step by step

Run from `D:\MlOPS_project` in PowerShell, with the venv active (`.venv\Scripts\activate`).
Live service: <https://escalation-service-five.vercel.app>

Set the URL once per PowerShell window:

```powershell
$env:APP_URL = "https://escalation-service-five.vercel.app"
```

| # | Step | Status | Video segment (B) |
| --- | --- | --- | --- |
| 1 | Canary on v5 | ✅ passed (agreement 0.99, recall 1.00, p95 1.07 s) | canary |
| 2 | Monitoring stack | ⏭️ next | monitoring |
| 3 | Drift alert | | monitoring and alert |
| 4 | Retrain loop (drift → retrain → promote → canary) | | (C records model and promotion) |
| 5 | Rollback drill | | canary and rollback drill |
| 6 | Clean up / reset | | |
| + | LLM traces in LangSmith | optional | reply path |

---

## 1. Canary on the live model ✅

```powershell
python scripts/canary.py --url $env:APP_URL --n 100 --expect-version 5
```

Expected: `canary: PASSED on 100 queries, model v5`.
It sends a few warm-up requests first and retries a request once on a start-up error, so the first run
after a deploy does not fail on cold instances. The last line shows how many requests were retried.

## 2. Monitoring stack (Prometheus, Alertmanager, Grafana, dispatcher)

1. Start **Docker Desktop**; wait for "Engine running".
2. Create the settings file (git-ignored):

   ```powershell
   Copy-Item monitoring/.env.example monitoring/.env
   notepad monitoring/.env
   ```

   Set:

   ```ini
   APP_HOST=escalation-service-five.vercel.app
   METRICS_TOKEN=<same value as in Vercel>
   SCRAPE_INTERVAL=15s
   GRAFANA_ADMIN_PASSWORD=<your choice>
   ```

   Leave `GH_DISPATCH_PAT` empty for now (dry run: the dispatcher only logs what it would send).
3. Start and check:

   ```powershell
   docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env up -d
   python monitoring/check_stack.py --grafana-password <your Grafana password>
   ```

4. Look:
   - Prometheus targets: <http://localhost:9090/targets> → `escalation` is **UP**
   - Grafana: <http://localhost:3000> (user `admin`) → dashboard **Escalation service**: model version 5, requests,
     latency, drift panel
   - Alertmanager: <http://localhost:9093>

🎥 Show Grafana: model version, traffic, latency, the PSI panel with the 0.2 line.

## 3. Drift alert

1. Send drifted traffic (300 requests at 5 per second, about 1 minute; `/predict` only, no OpenAI cost):

   ```powershell
   python scripts/simulate_traffic.py --url $env:APP_URL --scenario mixed --n 300 --rate 5
   ```

   Do not use `--scenario shout`: it barely drifts anything.
2. Check the service's own verdict:

   ```powershell
   curl.exe -s "$env:APP_URL/drift"
   ```

   Expected: `"alert": true`, several features with `"drifted": true`.
3. Watch it travel:
   - Grafana: PSI bars cross 0.2, drift status turns red.
   - Prometheus → Alerts: `DriftDetected` goes **pending**, then **firing** after 3 minutes.
   - Alertmanager: the alert appears, routed to `retrain-dispatch`.
   - Dispatcher (dry run):

     ```powershell
     docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env logs dispatcher
     ```

     It logs the `repository_dispatch` it would send.

🎥 This is the "monitoring and alert" segment: traffic → PSI → alert firing → dispatch.

## 4. Retrain loop

The canary warms the service up and retries a request once on a start-up error (connection error, 429, 5xx),
so a promotion is not rolled back because new instances were still loading the head.

Choose how to start it:

- **Automatically from the alert:** create a fine-grained token: GitHub → Settings → Developer settings →
  Personal access tokens → Fine-grained → Generate new token. Set Resource owner to `ALiAdnan3`, Repository
  access to *Only select repositories* → `mlops-escalation-phase1`, and Permissions → **Contents: Read and
  write**. Put it in `monitoring/.env` as `GH_DISPATCH_PAT=...`, then restart the dispatcher:

  ```powershell
  docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env up -d dispatcher
  ```

  The next firing alert starts `retrain.yml` (at most once per hour).
- **By hand:** GitHub → Actions → **retrain** → Run workflow (leave `drill_bad_version` empty).

Watch the run (about 10 to 20 minutes). Expected:
- `Retrain (challenger)`: a new version (v7 if nothing else registered first) as alias `challenger`
- `Promote`: drifted F1 about 0.895 → 0.929, clean quality held → **promoted**
- `Canary`: passes on the new version
- Then `curl.exe -s "$env:APP_URL/health"` shows the new version, with no redeploy

Running it a second time is **rejected** (same data, same model, no gain). That is correct.

## 5. Rollback drill

Stop the drift alert from starting more retrains first:

```powershell
docker compose -f monitoring/docker-compose.yml --env-file monitoring/.env stop dispatcher
```

GitHub → Actions → **retrain** → Run workflow, with `drill_bad_version` = **6** and reason `rollback drill`.

Expected:
- v6 (a deliberately weak model) is forced into production
- the canary **fails** (agreement about 0.59, recall about 0.27)
- `src.rollback` restores the previous champion; a second canary passes
- the job ends **red on purpose**
- `/health` shows the previous version again

🎥 This is the "canary and rollback drill" segment: bad model in → canary catches it → automatic rollback.

## 6. Clean up / reset

- Back to v5 for a fresh demo (needs DagsHub and Upstash in `.env`):
  `python -m src.rollback --to-version 5 --reason "reset for demo"`
- Push the drifted rows out of the 200-row window:
  `python scripts/simulate_traffic.py --url $env:APP_URL --scenario clean --n 250 --rate 5`
- Set `SCRAPE_INTERVAL=60s` in `monitoring/.env` again (Upstash free tier), or stop the stack:
  `docker compose -f monitoring/docker-compose.yml down`

## LLM traces in LangSmith (optional)

1. Vercel → escalation-service → Settings → Environment Variables (Production): add
   `LANGSMITH_TRACING` = `true`, `LANGSMITH_API_KEY` = your key (mark it sensitive),
   `LANGSMITH_PROJECT` = `escalation-service`. They take effect on the next deploy.
2. Ask the UI something that gets a polished reply (not an escalation), or:

   ```powershell
   curl.exe -s -X POST "$env:APP_URL/reply" -H "content-type: application/json" -d '{\"query\":\"where is my order\",\"fields\":{\"order_number\":\"A1002\"}}'
   ```

3. <https://smith.langchain.com> → project `escalation-service`: one trace per OpenAI call with the prompt,
   retrieved answers, reply, latency and tokens; filter by metadata `intent`, `escalate`, `model_version`.

🎥 Optional for the video: open one trace and show the grounded input next to the reply.

## If something goes wrong

See `docs/runbook.md`: health checks, rolling back a deploy or a model by hand, and every incident fixed so far.
