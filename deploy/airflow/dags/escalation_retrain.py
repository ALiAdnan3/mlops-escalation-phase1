"""Retraining pipeline for the escalation model, orchestrated by Airflow.

Airflow schedules, retries and records every step; the heavy work (embedding, training, MLflow) runs in
the trainer service, which already has the model's dependencies. That keeps this image the stock
apache/airflow one: the DAG only talks HTTP.

    check_preconditions   new labelled batch?  drift detected (or triggered by an alert / by hand)?
      -> train_challenger    trainer fits + scores + registers a challenger (gate left to us)
      -> wait_for_training   sensor on the trainer's /status
      -> gate                champion vs challenger on the fixed clean + shifted test sets
      -> branch: promoted -> verify_serving  (does the API really serve the new version?)
                                 -> branch: healthy -> release_done | unhealthy -> rollback
                 rejected -> keep_champion
Rollback runs only when verification itself says "unhealthy": a failed training or gate step never
touches the serving model.

Runs every 15 minutes (cheap: it skips unless there is drift *and* new labels) and on every
DriftDetected alert, which the trainer relays here through the REST API with conf {"trigger": "drift-alert"}.
A second DAG, escalation_rollback, swaps champion and previous on demand.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import requests
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import Param, PokeReturnValue, dag, get_current_context, task

TRAINER = os.environ.get("TRAINER_URL", "http://trainer:8100")
API = os.environ.get("API_URL", "http://api:8000")


def _admin() -> dict:
    return {"X-Admin-Token": os.environ["ADMIN_TOKEN"]}


def _client() -> dict:
    """Headers for the public /v1 API: an API key when the API requires one (API_KEYS)."""
    key = os.environ.get("API_KEY")
    return {"X-API-Key": key} if key else {}


def _status() -> dict:
    r = requests.get(f"{TRAINER}/status", timeout=30)
    r.raise_for_status()
    return r.json()


def should_retrain(status: dict, trigger: str) -> tuple[bool, str]:
    """Pure decision so it can be read (and tested) without Airflow."""
    if status.get("retrain_running"):
        return False, "a retraining run is already in progress"
    if not status.get("unseen_batches"):
        return False, "no labelled batch that no registered version has been trained on"
    if trigger == "schedule" and not (status.get("last_drift") or {}).get("detected"):
        return False, "no drift detected"
    return True, f"{trigger}: new batches {status['unseen_batches']}"


# Airflow's own retry policy: 30 s, then ~60 s, ... capped at 5 min (exponential backoff with jitter)
default_args = {"retries": 2, "retry_delay": timedelta(seconds=30), "retry_exponential_backoff": True,
                "max_retry_delay": timedelta(minutes=5), "owner": "mlops"}


@dag(
    dag_id="escalation_retrain",
    schedule="*/15 * * * *",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,                       # one retrain at a time, the trainer enforces it too
    default_args=default_args,
    params={"trigger": Param("schedule", type="string", enum=["schedule", "drift-alert", "manual"])},
    tags=["escalation", "retraining"],
    doc_md=__doc__,
)
def escalation_retrain():
    @task.short_circuit
    def check_preconditions() -> bool:
        trigger = get_current_context()["params"]["trigger"]
        ok, reason = should_retrain(_status(), trigger)
        print(f"retrain? {ok}: {reason}")
        return ok

    @task
    def train_challenger() -> float:
        trigger = get_current_context()["params"]["trigger"]
        started_at = datetime.now().timestamp()          # before the call: a run may finish very fast
        r = requests.post(f"{TRAINER}/retrain", params={"promote": "false", "trigger": f"airflow-{trigger}"},
                          headers=_admin(), timeout=30)
        r.raise_for_status()
        if not r.json()["started"]:
            raise RuntimeError(f"trainer refused: {r.json()['reason']}")
        return started_at

    @task.sensor(poke_interval=20, timeout=3600, mode="reschedule")
    def wait_for_training(started_at: float) -> PokeReturnValue:
        s = _status()
        report = s.get("last_retrain") or {}
        done = not s["retrain_running"] and report.get("finished_at", 0) >= started_at
        return PokeReturnValue(is_done=done, xcom_value=report if done else None)

    @task
    def gate(report: dict) -> dict:
        if "error" in report:
            raise RuntimeError(f"training failed: {report['error']}")
        r = requests.post(f"{TRAINER}/gate", json={"version": report["version"]}, headers=_admin(), timeout=300)
        r.raise_for_status()
        decision = r.json()
        for line in decision["reasons"]:
            print(line)
        return decision

    @task.branch
    def promoted_or_not(decision: dict) -> str:
        return "verify_serving" if decision["promoted"] else "keep_champion"

    @task
    def verify_serving(decision: dict) -> bool:
        """Healthy = the API serves the new version and answers a request, within ~3 minutes (model download)."""
        problem = "not checked"
        for _ in range(18):
            try:
                info = requests.get(f"{API}/v1/model", headers=_client(), timeout=10).json()
                if info.get("registry_version") == str(decision["version"]):
                    sample = requests.post(f"{API}/v1/escalation", json={"query": "I want to talk to a human"},
                                           headers=_client(), timeout=10)
                    sample.raise_for_status()
                    print(f"API serves v{decision['version']}: {sample.json()}")
                    return True
                problem = f"API serves {info.get('model_version')}, expected v{decision['version']}"
            except requests.RequestException as e:
                problem = f"{type(e).__name__}: {e}"
            time.sleep(10)
        print(f"unhealthy after promotion: {problem}")
        return False

    @task.branch
    def healthy_or_rollback(healthy: bool) -> str:
        return "release_done" if healthy else "rollback"

    @task
    def rollback() -> None:
        r = requests.post(f"{TRAINER}/rollback", headers=_admin(), timeout=60)
        r.raise_for_status()
        raise RuntimeError(f"new model unhealthy, rolled back: {r.json()}")   # mark the run failed for humans

    keep_champion = EmptyOperator(task_id="keep_champion")
    release_done = EmptyOperator(task_id="release_done")

    started = train_challenger()
    check_preconditions() >> started                 # a short-circuit skip skips everything below
    decision = gate(wait_for_training(started))
    verify = verify_serving(decision)
    promoted_or_not(decision) >> [verify, keep_champion]
    healthy_or_rollback(verify) >> [release_done, rollback()]


@dag(dag_id="escalation_rollback", schedule=None, start_date=datetime(2026, 11, 1), catchup=False,
     tags=["escalation", "operations"], doc_md="Swap the `champion` and `previous` aliases; the API follows.")
def escalation_rollback():
    @task
    def rollback() -> dict:
        r = requests.post(f"{TRAINER}/rollback", headers=_admin(), timeout=60)
        r.raise_for_status()
        return r.json()

    rollback()


escalation_retrain()
escalation_rollback()
