# 5-minute demo script

Shows the four things the final brief asks for: **live prediction → drift alert → retraining trigger →
model promotion** (plus rollback). Run against the cloud VM (`https://app.<ip>.sslip.io`) or locally
(`make up`, API on `http://localhost:8000`). Commands below use `$API` and `$TRAINER`.

```bash
export API=http://localhost:8000          # or https://app.<ip>.sslip.io
export TRAINER=http://localhost:8100      # on the VM: through the SSH tunnel
export ADMIN_TOKEN=change-me-admin        # whatever is in .env
```

## Before recording (2 minutes, off camera)

1. `docker compose ps`: every service is `running`/`healthy`, and `bootstrap` has exited 0.
2. Open tabs: the UI (`$API`), Grafana → *Model behaviour & closed loop* (time range: last 15 minutes,
   refresh 10s), Alertmanager (`:9093`), MLflow → Models → `escalation-model` (`:5000`).
3. Warm up with clean traffic so the drift panel shows a calm baseline:
   `python -m src.monitoring.simulate traffic --clean --n 150 --url $API`
4. Lower the timings for a snappy demo (optional; defaults are 60 s drift checks, 30 s alias polling):
   `DRIFT_INTERVAL_S=20 RELOAD_INTERVAL_S=10 docker compose up -d trainer api`

## On camera

| Time | Show | Say |
| --- | --- | --- |
| 0:00 | Architecture diagram (README) | "Trained escalation model in an MLflow registry, served by FastAPI, monitored by Prometheus/Grafana/Evidently, retrained by a trainer service when drift fires." |
| 0:30 | **UI → "speak to a real person"** | Escalate, probability vs threshold, highlighted words ("speak", "person") from occlusion, closest KB answers. Then "how do I track my order" → bot answers. Chat tab: one handoff with a ticket id. |
| 1:15 | Grafana top row | Champion **v1**, drift **no**, escalation rate inside its band, latency on *API overview*. |
| 1:30 | Terminal: `python -m src.monitoring.simulate traffic --n 300 --url $API` | "A new SMS channel: chat-speak and typos." Show 2-3 example queries from the output. |
| 1:45 | `python -m src.monitoring.simulate batch` | "Agents labelled a batch of these tickets; it lands in data/new_batches." (On the VM, run it inside the trainer: `docker compose exec -u root trainer python -m src.monitoring.simulate batch --out data/new_batches` (root because the folder is a bind mount owned by the host user).) |
| 2:00 | Grafana: **drift share climbs past 0.5**, *Drift detected* turns red; `$TRAINER/drift/report` (Evidently HTML) | "Evidently compares the last 200 predictions with the champion's reference: retrieval scores and predicted probability shifted." |
| 2:30 | Alertmanager: **DriftDetected firing** → Grafana *Retraining: running* | "Alertmanager's webhook calls the trainer: retraining starts automatically." `curl $TRAINER/status` shows `retrain_running: true`. |
| 3:00 | MLflow: new run `retrain-…`, metrics champion vs challenger | "Same config, trained on train + the new batch. Scored on the fixed clean test set and the shifted test set." |
| 3:30 | `curl $TRAINER/status` → `last_retrain.reasons` | "Promotion policy: no clean-test metric may drop more than 0.005, and shifted F1 must improve: 0.725 → 0.848. Promoted." |
| 3:50 | MLflow Models: `champion` → **v2**, `previous` → v1; Grafana *Champion version* = 2; UI header shows the new version | "The API follows the alias, so it swaps the model without a restart." |
| 4:15 | **Rollback**: `curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" $TRAINER/rollback` | Champion back to v1 in MLflow and in the UI header. "One call, no redeploy." (Roll forward again the same way.) |
| 4:35 | GitHub Actions run (PR) | "Every PR runs the data-validation gate and the evaluation gate against the production benchmark; if the candidate is worse, the job fails and deploy.yml never runs." Show `reports/comparison.md` in the job summary. |
| 4:55 | Wrap-up | Live URL, repo link. |

## If something doesn't fire

- Drift stays low: check `curl $TRAINER/status` → `last_drift.n_current`; the job needs at least 50
  predictions **from the current model version**. Send more traffic.
- Alert doesn't reach the trainer: `DriftDetected` has `for: 1m`, plus Alertmanager's `group_wait: 10s`.
  Allow about 2 minutes. Manual trigger as a fallback:
  `curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" $TRAINER/retrain`.
- Retrain says "no labelled batches": run the `simulate batch` step.
- Trainer logs `no labelled batch the champion hasn't been trained on`: on purpose. Drop a new batch
  (`simulate batch`) and the next alert (or `POST /retrain`) uses it.
- Order matters for a smooth take: create the batch **before** sending the shifted traffic.
- Cooldown: a second drift alert within 15 minutes is ignored on purpose (`RETRAIN_COOLDOWN_S`).
