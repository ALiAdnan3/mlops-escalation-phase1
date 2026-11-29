# Local deployment and observability

One `docker compose` file at the repo root runs the API plus Prometheus, Alertmanager, Pushgateway,
Grafana, Loki and Alloy. A local LLM (Ollama) is optional.

## Start

```bash
make up        # API + monitoring, LLM off (answers come from the extractive fallback)
make up-llm    # same, plus Ollama; pulls llama3.2:3b on first run (a couple of GB)
make down      # stop everything (volumes are kept)
```

If you don't have `make`, the equivalents are `docker compose up -d --build` and
`LLM_ENABLED=true docker compose --profile llm up -d --build`.

## Where things are

| What | URL |
| --- | --- |
| API (docs at `/docs`) | http://localhost:8000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Pushgateway | http://localhost:9091 |
| Loki (API only) | http://localhost:3100 |
| Alloy UI | http://localhost:12345 |
| Ollama (profile `llm`) | http://localhost:11434 |

Grafana comes with two dashboards already loaded: **API overview** and **Model behaviour**.

## Credentials

Grafana login is `admin` / `change-me`. Change it before exposing anything:

```bash
GRAFANA_ADMIN_PASSWORD='something-better' docker compose up -d grafana
```

The password is only read the first time Grafana creates its database. If you already started it, either
reset it with `docker compose exec grafana grafana cli admin reset-admin-password <new>` or drop the
volume (`docker compose down -v` also wipes metrics and logs). Anonymous access is off. Other settings
(`LLM_MODEL`, `LOG_LEVEL`, ...) can go in a local `.env` file next to `docker-compose.yml`.

## Seeing alerts

- Prometheus **Alerts** page (http://localhost:9090/alerts) shows each rule as inactive, pending or firing.
- Alertmanager (http://localhost:9093) lists what is firing. By default it sends nowhere; add a receiver
  in `alertmanager/alertmanager.yml` (there is a commented webhook example) to get notifications.

Rules live in `prometheus/alerts.yml`: 5xx ratio, `/v1/escalation` p95, escalation rate outside
0.15 to 0.40, LLM fallback rate, drift detected, target down.

## Validate the configs

Run from the repo root (in Git Bash on Windows, prefix with `MSYS_NO_PATHCONV=1`):

```bash
docker compose config -q

P=prom/prometheus:v3.9.1
docker run --rm -v "$PWD/deploy/compose/prometheus:/p" --entrypoint promtool $P check config /p/prometheus.yml
docker run --rm -v "$PWD/deploy/compose/prometheus:/p" --entrypoint promtool $P check rules /p/alerts.yml
docker run --rm -v "$PWD/deploy/compose/prometheus:/p" --entrypoint promtool $P test rules /p/alerts_test.yml

docker run --rm -v "$PWD/deploy/compose/alertmanager:/a" --entrypoint amtool prom/alertmanager:v0.30.0 check-config /a/alertmanager.yml
docker run --rm -v "$PWD/deploy/compose/alloy:/c" grafana/alloy:v1.12.0 fmt /c/config.alloy > /dev/null
```

## Troubleshooting

- **API is unhealthy / restarting**: `docker compose logs api`. Most often the model is missing at
  `/app/models/champion`; run the pipeline (`make reproduce`) and rebuild.
- **Prometheus target `api` is down**: check http://localhost:9090/targets. The API must be healthy first.
- **Grafana panels empty**: widen the time range and send some traffic. The `/v1/escalation` and
  `/v1/chat` panels stay empty until requests arrive. The in-flight panel needs the in-progress gauge
  enabled in the instrumentator.
- **No logs in Grafana**: open the Alloy UI (port 12345) and check that `loki.source.docker` has targets.
  Alloy needs access to `/var/run/docker.sock`. On Docker Desktop this works as-is.
- **`ollama-pull` is slow or fails**: the first pull downloads the whole model; check
  `docker compose logs ollama-pull`. The API falls back to extractive answers while the LLM is unavailable.
- **Port already in use**: change the left side of the port mapping in `docker-compose.yml`.
- **Drift panels empty**: they only fill after the drift job pushes to Pushgateway (job `drift_monitor`).
