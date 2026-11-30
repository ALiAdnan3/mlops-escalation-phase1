# syntax=docker/dockerfile:1.7
# One Dockerfile, three targets:
#   reproduce  `docker build --target reproduce -t escalation-reproduce . && docker run --rm escalation-reproduce`
#              rebuilds the whole DVC pipeline from the pinned HF revision and checks the registered metrics
#   serve      the API + UI (models/champion baked in as a fallback; follows the registry alias when set)
#   trainer    drift monitor + retraining worker (also used for the one-shot registry bootstrap)
# serve/trainer need `dvc repro` (or `dvc pull`) first, so models/champion and data/processed exist.
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/hf
WORKDIR /app
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app

# ---------------------------------------------------------------- reproduce
FROM base AS reproduce
RUN apt-get update && apt-get install -y --no-install-recommends git make \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock .
# the lock carries the PyTorch CPU index, so no CUDA wheels are pulled
RUN pip install -r requirements.lock
COPY params.yaml dvc.yaml dvc.lock Makefile .dvcignore ./
COPY .dvc/config .dvc/config
COPY configs/ configs/
COPY src/ src/
COPY scripts/ scripts/
COPY reports/ reports/
# DVC normally wants git; this image has no history, so run it without SCM. The committed metrics are kept
# aside as the reference before `dvc repro -f` overwrites them.
RUN dvc config --local core.no_scm true \
    && mkdir -p /reference && cp reports/registered_metrics.json reports/baseline_metrics.json /reference/
ENV MLFLOW_TRACKING_URI=sqlite:///mlflow.db
CMD ["sh", "-c", "dvc repro -f && python scripts/reproduce_check.py --ref-dir /reference --cross-platform"]

# ---------------------------------------------------------------- serve
FROM base AS serve
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
COPY src/ src/
COPY params.yaml .
COPY models/champion/ models/champion/
ENV MODEL_DIR=/app/models/champion \
    PREDICTION_LOG_PATH=/app/logs/predictions.jsonl \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS=1
# OMP_NUM_THREADS=1: concurrent requests each running torch on every core oversubscribe the CPU.
# Load test (D54): p50 190 -> 49 ms, p95 600 -> 210 ms at 10 users.
RUN mkdir -p /app/logs && chown app:app /app/logs
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=3)"
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

# ---------------------------------------------------------------- trainer
FROM base AS trainer
COPY requirements.lock .
RUN pip install -r requirements.lock
COPY params.yaml ./
COPY configs/ configs/
COPY src/ src/
COPY data/processed/ data/processed/
COPY models/champion/ models/champion/
COPY reports/candidate_metrics.json reports/candidate_metrics.json
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN mkdir -p data/new_batches models/retrain reports/drift .cache logs \
    && chown -R app:app data/new_batches models/retrain reports .cache logs
USER 10001
EXPOSE 8100
CMD ["uvicorn", "src.retraining.service:app", "--host", "0.0.0.0", "--port", "8100"]
