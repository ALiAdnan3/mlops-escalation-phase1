# CPU-only image: `docker build` bakes dependencies + the pinned embedding models,
# `docker run` reproduces the pipeline and compares the metrics with the committed ones.
#   docker build -t escalation-phase1 .
#   docker run --rm escalation-phase1                      # logs MLflow to a local sqlite file
#   docker run --rm --env-file .env escalation-phase1      # logs to DagsHub (needs DAGSHUB_* in .env)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false DVC_NO_ANALYTICS=1 HF_HOME=/opt/hf

# git: DVC needs it, and reproduce.py reads the committed metrics with `git show HEAD:...`
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
 && rm -rf /var/lib/apt/lists/* && git config --system --add safe.directory /app
WORKDIR /app

# 1) dependencies: exact versions from the lock; torch from the CPU index (no CUDA wheels)
COPY requirements.lock docker/prepare_lock.py /tmp/build/
RUN python /tmp/build/prepare_lock.py /tmp/build/requirements.lock /tmp/build/req.txt /tmp/build/torch.txt \
 && pip install --index-url https://download.pytorch.org/whl/cpu --no-deps -r /tmp/build/torch.txt \
 && pip install -r /tmp/build/req.txt \
 && (pip check || echo "WARNING: pip check reported the issues above")

# 2) pinned embedding models (revisions from params.yaml), cached in the image
COPY params.yaml ./
COPY src/__init__.py src/fetch_models.py src/
RUN python -m src.fetch_models

# 3) the repository, with .git (needed for the committed-metrics comparison)
COPY . .
CMD ["python", "-m", "src.reproduce", "--force"]