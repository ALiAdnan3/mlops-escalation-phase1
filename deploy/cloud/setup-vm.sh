#!/usr/bin/env bash
# One-time setup of an Ubuntu 22.04/24.04 VM (Azure, GCP or AWS) to run the full stack.
# Usage on the VM:  curl -fsSL <raw url of this file> | REPO_URL=https://github.com/<owner>/<repo>.git bash
# or copy it over and run:  REPO_URL=... bash setup-vm.sh
set -euo pipefail

REPO_URL=${REPO_URL:?set REPO_URL to the GitHub repo}
APP_DIR=/opt/escalation

# Docker Engine + compose plugin from Docker's official apt repo
if ! command -v docker >/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl git
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER"
fi

# 2 GB swap: torch + two Python services + Grafana stack is tight on a 4 GB VM
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

sudo mkdir -p "$APP_DIR" && sudo chown "$USER" "$APP_DIR"
[ -d "$APP_DIR/.git" ] || git clone "$REPO_URL" "$APP_DIR"
# the trainer container (uid 10001) reads labelled batches from this bind-mounted folder
mkdir -p "$APP_DIR/data/new_batches"   # DVC-tracked, so absent in a fresh clone (D58)
chmod 777 "$APP_DIR/data/new_batches"

cat <<MSG

Done. Next (log out and back in once so the docker group applies):
  cd $APP_DIR
  cp .env.example .env    # set GRAFANA_ADMIN_PASSWORD and ADMIN_TOKEN to strong values
  # images built by GitHub Actions (deploy.yml); make the GHCR packages public or 'docker login ghcr.io'
  export REGISTRY=ghcr.io/<owner>/<repo> IMAGE_TAG=latest DOMAIN=\$(curl -s ifconfig.me).sslip.io
  docker compose -f docker-compose.yml -f deploy/compose/docker-compose.prod.yml up -d
  echo "UI: https://app.\$DOMAIN   Grafana: https://grafana.\$DOMAIN"
MSG
