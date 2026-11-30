# One-command entry points. On Windows without make, run the commands under each target directly
# (they are plain shell lines) from Git Bash or PowerShell.
PY ?= python

.PHONY: install lint test reproduce reproduce-check serve up up-llm up-airflow down evidence lock

install:            ## exact versions used for the registered run
	$(PY) -m pip install -r requirements.lock

lint:
	ruff check .

test:
	$(PY) -m pytest -q

# Rebuild every stage from the pinned Hugging Face revision. No DagsHub credentials -> MLflow logs to
# local sqlite:///mlflow.db, so graders need no account.
reproduce:
	dvc repro -f
	$(PY) scripts/reproduce_check.py

# Compare reports/registered_metrics.json with the committed version (tolerance 1e-3).
reproduce-check:
	$(PY) scripts/reproduce_check.py

serve:              ## API on http://localhost:8000 (docs at /docs)
	uvicorn src.serving.main:app --host 0.0.0.0 --port 8000

up:                 ## API + Prometheus + Grafana + Loki + Alloy + Alertmanager + Pushgateway
	docker compose up -d --build

up-llm:             ## same, plus Ollama (pulls the LLM on first start)
	docker compose --profile llm up -d --build

up-airflow:         ## same, plus Airflow orchestrating retraining (UI on http://127.0.0.1:8088)
	docker compose -f docker-compose.yml -f deploy/airflow/docker-compose.airflow.yml up -d --build

down:
	docker compose -f docker-compose.yml -f deploy/airflow/docker-compose.airflow.yml --profile llm down

evidence:           ## MLflow runs -> docs/submission/mlflow_runs.csv
	$(PY) scripts/export_runs.py

lock:               ## re-pin requirements.lock (CPU torch on Linux/Windows; the extra index line is needed by pip)
	uv pip compile requirements.txt --universal --python-version 3.11 --torch-backend cpu --emit-index-url -o requirements.lock
	sed -i '/^--index-url/a --extra-index-url https://download.pytorch.org/whl/cpu' requirements.lock
