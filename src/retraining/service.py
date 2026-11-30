"""Trainer service: watches for drift, retrains on alert, promotes or rejects, and can roll back.

  background   every DRIFT_INTERVAL_S: Evidently drift of the live prediction log vs the champion's
               reference -> Pushgateway (support_drift_*) -> Prometheus rule DriftDetected
  POST /alerts        Alertmanager webhook; a firing DriftDetected starts a retrain (single flight + cooldown),
                      or, when AIRFLOW_URL is set, triggers the `escalation_retrain` DAG instead
  POST /retrain       start a run; ?promote=false leaves the gate to the caller   (X-Admin-Token)
  POST /gate          champion-vs-challenger gate for a retrained version         (X-Admin-Token)
  POST /rollback      champion <-> previous                                       (X-Admin-Token)
  GET  /status        aliases, unseen batches, last drift result, last retrain report
  GET  /drift/report  latest Evidently HTML report
  GET  /metrics       support_retrain_* for Grafana
Run: uvicorn src.retraining.service:app --port 8100
"""
from __future__ import annotations

import hmac
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
import mlflow
import pandas as pd
import yaml
from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.common.logs import configure_logging
from src.common.resilience import retrying
from src.common.tracing import setup_tracing
from src.monitoring import drift
from src.registry import promote
from src.retraining.retrain import fetch_version, gate, retrain
from src.training.model import EscalationModel

log = logging.getLogger("worker")

RETRAINS = Counter("support_retrain_runs_total", "Retraining runs by outcome", ["outcome"])
RETRAIN_SECONDS = Histogram("support_retrain_duration_seconds", "Retraining wall time",
                            buckets=[30, 60, 120, 240, 480, 960])
RETRAIN_RUNNING = Gauge("support_retrain_in_progress", "1 while a retraining run is active")
CHAMPION_VERSION = Gauge("support_registry_champion_version", "Registry version behind the champion alias")


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    prediction_log_path: str = "logs/predictions.jsonl"
    pushgateway_url: str = "localhost:9091"
    drift_interval_s: int = 60
    drift_window: int = 200            # most recent predictions compared with the reference
    drift_min_samples: int = 50        # fewer than this -> no verdict (too noisy)
    drift_share: float = 0.5           # dataset drift when >= half the columns drifted
    batches_dir: str = "data/new_batches"
    work_dir: str = "models/retrain"
    reports_dir: str = "reports/drift"
    api_url: str = "http://localhost:8000"
    admin_token: str | None = None
    retrain_cooldown_s: int = 900      # alerts re-fire; don't retrain on the same drift every few minutes
    # set when Airflow owns retraining (deploy/airflow): alerts become DAG runs instead of in-process runs
    airflow_url: str | None = None
    airflow_username: str = "airflow"
    airflow_password: str = "airflow"
    airflow_dag_id: str = "escalation_retrain"
    log_level: str = "INFO"


class Worker:
    def __init__(self, settings: WorkerSettings):
        self.s = settings
        params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
        self.name = params["mlflow"]["registered_model"]
        self.val = pd.read_parquet(Path(params["train"]["splits_dir"]) / "val.parquet")
        self.client = mlflow.MlflowClient()
        self._champion: tuple[str, Path, pd.DataFrame] | None = None    # (version, dir, drift reference)
        self._job_lock = threading.Lock()
        self.last_drift: dict | None = None
        self.last_retrain: dict | None = None
        self.last_retrain_finished = 0.0

    # ------------------------------------------------------------------ drift
    def champion(self) -> tuple[str, Path, pd.DataFrame]:
        mv = promote.get_alias(self.client, self.name, promote.CHAMPION)
        if mv is None:
            raise RuntimeError("registry has no champion yet")
        if self._champion is None or self._champion[0] != mv.version:
            model_dir = fetch_version(self.name, mv.version)
            reference = drift.reference_frame(EscalationModel.load(model_dir), self.val)
            self._champion = (mv.version, model_dir, reference)
            CHAMPION_VERSION.set(int(mv.version))
            log.info("drift reference built", extra={"model_version": f"v{mv.version}"})
        return self._champion

    def check_drift(self) -> dict:
        version, _, reference = self.champion()
        current = drift.read_window(self.s.prediction_log_path, f"v{version}", self.s.drift_window)
        if len(current) < self.s.drift_min_samples:
            result = {"ts": time.time(), "n_current": len(current), "drift_share": 0.0, "drifted_columns": 0,
                      "detected": False, "columns": {}, "note": f"waiting for {self.s.drift_min_samples} predictions"}
        else:
            result = drift.compute_drift(reference, current, self.s.drift_share,
                                         html_path=Path(self.s.reports_dir) / "latest.html")
        result["model_version"] = f"v{version}"
        drift.push_metrics(self.s.pushgateway_url, result, f"v{version}")
        self.last_drift = result
        return result

    def drift_loop(self) -> None:
        while True:
            try:
                r = self.check_drift()
                log.info("drift check", extra={"decision": f"detected={r['detected']} share={r['drift_share']:.2f} "
                                                           f"n={r['n_current']}"})
            except Exception:
                log.exception("drift check failed")
            time.sleep(self.s.drift_interval_s)

    # ------------------------------------------------------------------ retraining
    def start_retrain(self, trigger: str, auto_promote: bool = True) -> tuple[bool, str]:
        # take the lock here (not in the thread) so two alerts arriving together can't both start a run
        if not self._job_lock.acquire(blocking=False):
            return False, "a retraining run is already in progress"
        cooldown_left = self.last_retrain_finished + self.s.retrain_cooldown_s - time.time()
        reason = None
        if trigger == "drift-alert" and cooldown_left > 0:
            reason = f"cooldown: {int(cooldown_left)}s left since the last run"
        elif trigger == "drift-alert" and not self.unseen_batches():
            # drift without new labels: retraining on the same data can't help, the alert stays for a human.
            # Also stops an operator's rollback from being undone by re-learning the same batch.
            reason = "no labelled batch that no registered version has been trained on"
        if reason:
            self._job_lock.release()
            return False, reason
        threading.Thread(target=self._retrain_job, args=(trigger, auto_promote), daemon=True).start()
        return True, "started"

    def _retrain_job(self, trigger: str, auto_promote: bool = True) -> None:
        """Runs with self._job_lock already held by start_retrain; releases it when done."""
        try:
            RETRAIN_RUNNING.set(1)
            start = time.time()
            try:
                version, model_dir, _ = self.champion()
                out = Path(self.s.work_dir) / time.strftime("%Y%m%d-%H%M%S")
                report = retrain(model_dir, version, self.s.batches_dir, str(out), trigger=trigger,
                                 auto_promote=auto_promote)
                outcome = {True: "promoted", False: "rejected", None: "pending"}[report["promoted"]]
                RETRAINS.labels(outcome).inc()
                if report["promoted"]:
                    self.notify_api()
                log.info("retrain finished", extra={"decision": outcome, "model_version": f"v{report['version']}"})
            except Exception as e:
                RETRAINS.labels("failed").inc()
                report = {"error": f"{type(e).__name__}: {e}", "trigger": trigger}
                log.exception("retrain failed")
            finally:
                RETRAIN_SECONDS.observe(time.time() - start)
                RETRAIN_RUNNING.set(0)
            self.last_retrain = {**report, "finished_at": time.time(), "duration_s": round(time.time() - start, 1)}
            self.last_retrain_finished = time.time()
        finally:
            self._job_lock.release()

    def unseen_batches(self) -> list[str]:
        """Labelled batch files that no registered version (champion, rejected or rolled back) used yet."""
        used: set[str] = set()
        for mv in self.client.search_model_versions(f"name='{self.name}'"):
            used.update(b for b in (mv.tags or {}).get("batches", "").split(",") if b)
        return [f.name for f in sorted(Path(self.s.batches_dir).glob("*.parquet")) if f.name not in used]

    def run_gate(self, version: str) -> tuple[bool, list[str]]:
        tolerance = yaml.safe_load(open("params.yaml", encoding="utf-8"))["evaluate"]["tolerance"]
        ok, reasons = gate(self.client, self.name, version, tolerance)
        RETRAINS.labels("promoted" if ok else "rejected").inc()
        if ok:      # in the background: the API reload may take minutes, the caller only needs the decision
            threading.Thread(target=self.notify_api, daemon=True).start()
        log.info("gate", extra={"decision": "promoted" if ok else "rejected", "model_version": f"v{version}"})
        return ok, reasons

    def trigger_airflow(self, conf: dict, run_id: str | None = None) -> str:
        """Start a DAG run through the Airflow 3 REST API (JWT from /auth/token). Returns the run id."""
        return _post_dag_run(self.s, conf, run_id)

    def notify_api(self) -> None:
        """Ask the API to pick up the new alias now (its poller would within RELOAD_INTERVAL_S anyway)."""
        if not self.s.admin_token:
            return
        try:
            _reload_api(self.s.api_url, self.s.admin_token)
        except Exception as e:
            log.warning("api reload request failed (%s); the API poller will catch up", e)


# outgoing calls: transient failures (connection, timeout, 429/5xx) are retried with backoff + jitter
@retrying(attempts=4, base=1.0, cap=10.0)
def _reload_api(api_url: str, token: str) -> None:
    httpx.post(f"{api_url}/admin/reload", headers={"X-Admin-Token": token}, timeout=120).raise_for_status()


@retrying(attempts=4, base=1.0, cap=10.0)
def _post_dag_run(s: WorkerSettings, conf: dict, run_id: str | None = None) -> str:
    """POST a DAG run. With a run_id the call is idempotent: if a retry (or a re-sent alert) finds the
    run already created, Airflow answers 409 and we treat that as success instead of starting a second run."""
    base = s.airflow_url.rstrip("/")
    body = {"logical_date": None, "conf": conf} | ({"dag_run_id": run_id} if run_id else {})
    with httpx.Client(timeout=15) as c:
        tok = c.post(f"{base}/auth/token", json={"username": s.airflow_username, "password": s.airflow_password})
        tok.raise_for_status()
        run = c.post(f"{base}/api/v2/dags/{s.airflow_dag_id}/dagRuns",
                     headers={"Authorization": f"Bearer {tok.json()['access_token']}"}, json=body)
        if run.status_code == 409 and run_id:
            return run_id
        run.raise_for_status()
    return run.json()["dag_run_id"]


settings = WorkerSettings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    app.state.worker = Worker(settings)
    threading.Thread(target=app.state.worker.drift_loop, daemon=True).start()   # daemon: dies with the process
    yield


app = FastAPI(title="Escalation trainer", version="1.0.0", lifespan=lifespan)
setup_tracing("escalation-trainer", app)      # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set


def require_admin(token: str | None) -> None:
    if not settings.admin_token or not hmac.compare_digest(token or "", settings.admin_token):
        raise HTTPException(403, "admin token required")


@app.post("/alerts")
def alerts(body: Annotated[dict, Body()]):
    # plain def: start_retrain may query the registry, so keep it off the event loop
    received = [(a.get("labels", {}).get("alertname"), a.get("status")) for a in body.get("alerts", [])]
    firing = [a for a in body.get("alerts", []) if a.get("status") == "firing"
              and a.get("labels", {}).get("alertname") == "DriftDetected"]
    if not firing:
        log.info("alert webhook ignored", extra={"decision": f"received={received}"})
        return {"started": False, "reason": "no firing DriftDetected alert"}
    if settings.airflow_url:
        # Airflow owns retraining: hand the alert over; the DAG decides whether there is anything to train on
        # one DAG run per alert occurrence: Alertmanager re-sends the same alert (same fingerprint and
        # startsAt), which maps to the same run id, so repeats are no-ops (idempotency key)
        a = firing[0]
        key = re.sub(r"[^A-Za-z0-9_.-]", "", f"{a.get('fingerprint', 'na')}_{a.get('startsAt', '')}")[:200]
        try:
            run_id = app.state.worker.trigger_airflow({"trigger": "drift-alert"}, run_id=f"drift_alert__{key}")
        except Exception as e:
            log.exception("airflow trigger failed")
            raise HTTPException(502, f"could not trigger Airflow: {type(e).__name__}") from e
        log.info("drift alert relayed to airflow", extra={"decision": run_id})
        return {"started": True, "reason": f"airflow dag run {run_id}"}
    started, reason = app.state.worker.start_retrain("drift-alert")
    log.info("drift alert received", extra={"decision": reason})
    return {"started": started, "reason": reason}


@app.post("/retrain")
def manual_retrain(x_admin_token: Annotated[str | None, Header()] = None, promote: bool = True,
                   trigger: str = "manual"):
    require_admin(x_admin_token)
    started, reason = app.state.worker.start_retrain(trigger[:40], auto_promote=promote)
    return {"started": started, "reason": reason}


@app.post("/gate")
def run_gate(version: Annotated[str, Body(embed=True)], x_admin_token: Annotated[str | None, Header()] = None):
    require_admin(x_admin_token)
    w = app.state.worker
    # hold the job lock, so a gate can't overlap a retrain or a second (retried) gate call
    if not w._job_lock.acquire(blocking=False):
        raise HTTPException(409, "a retraining run or another gate is in progress")
    try:
        promoted, reasons = w.run_gate(version)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    finally:
        w._job_lock.release()
    return {"version": version, "promoted": promoted, "reasons": reasons,
            "aliases": promote.status(w.client, w.name)}


@app.post("/rollback")
def rollback(x_admin_token: Annotated[str | None, Header()] = None):
    require_admin(x_admin_token)
    w = app.state.worker
    version = promote.rollback(w.client, w.name)
    w.notify_api()
    return {"champion": version, "aliases": promote.status(w.client, w.name)}


@app.get("/status")
def status():
    w = app.state.worker
    return {"aliases": promote.status(w.client, w.name), "retrain_running": w._job_lock.locked(),
            "unseen_batches": w.unseen_batches(),
            "last_drift": w.last_drift, "last_retrain": w.last_retrain}


@app.get("/drift/report")
def drift_report():
    path = Path(settings.reports_dir) / "latest.html"
    if not path.exists():
        raise HTTPException(404, "no drift report yet (needs enough live predictions)")
    return FileResponse(path)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}
