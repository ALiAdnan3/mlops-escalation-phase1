# Cloud deployment (one VM, docker compose)

The whole system (API + UI, MLflow registry, trainer, Prometheus, Alertmanager, Grafana, Loki) runs on one
VM with the same `docker-compose.yml` used locally, plus `deploy/compose/docker-compose.prod.yml`, which
swaps local builds for the GHCR images CI produced and adds Caddy for HTTPS. What you test locally is what
runs in the cloud.

**Why a VM and not a managed container service:** the closed loop needs long-running pieces that talk to
each other: the registry, the trainer's drift loop, and Prometheus to Alertmanager to trainer. Cloud Run,
App Runner and Container Apps fit the stateless API well, but the rest would need several managed
services. A single VM is the simplest honest deployment for a demo. The k8s manifests in `deploy/k8s/`
are the path to scale out later.

## Size

| | Minimum | Comfortable |
| --- | --- | --- |
| vCPU / RAM | 2 / 4 GB (+2 GB swap, the setup script adds it) | 2 / 8 GB |
| Azure | `Standard_B2s` | `Standard_B2ms` |
| GCP | `e2-medium` | `e2-standard-2` |
| AWS | `t3.medium` | `t3.large` |
| Disk | 30 GB | 30 GB |

**Free credit:** Azure for Students ($100, no credit card), the GCP free trial ($300, card required) or
AWS's new-account credits. A B2s or e2-medium for the demo period fits inside any of them. Stop the VM
when you're not demoing.

## Steps (Azure for Students, `az` CLI)

```bash
az login
az group create -n escalation-rg -l westeurope
az vm create -g escalation-rg -n escalation-vm --image Ubuntu2404 --size Standard_B2s \
  --admin-username azureuser --generate-ssh-keys --os-disk-size-gb 30 --public-ip-sku Standard
az vm open-port -g escalation-rg -n escalation-vm --port 80 --priority 1010
az vm open-port -g escalation-rg -n escalation-vm --port 443 --priority 1020
IP=$(az vm show -d -g escalation-rg -n escalation-vm --query publicIps -o tsv)
scp deploy/cloud/setup-vm.sh azureuser@$IP:~ && ssh azureuser@$IP "REPO_URL=https://github.com/<owner>/<repo>.git bash setup-vm.sh"
```

GCP equivalent:
`gcloud compute instances create escalation-vm --machine-type e2-medium --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB --tags http-server,https-server`
then run the same `setup-vm.sh` over SSH.

Then on the VM follow the printed instructions. The live URLs are `https://app.<ip>.sslip.io` (UI + API,
`/docs` for OpenAPI) and `https://grafana.<ip>.sslip.io`. sslip.io is a free wildcard DNS that resolves
`anything.<ip>.sslip.io` to `<ip>`, so Caddy can get a real Let's Encrypt certificate without buying a domain.

## Continuous deployment

`.github/workflows/deploy.yml` runs after CI passes on `main`. That's the eval gate: a worse model never
gets here. It pushes `api` and `trainer` images to GHCR and, once these repository secrets exist, SSHes
to the VM and rolls out the new tag:

| Secret | Value |
| --- | --- |
| `DEPLOY_HOST` | VM public IP |
| `DEPLOY_USER` | `azureuser` (or your user) |
| `DEPLOY_SSH_KEY` | a private key whose public half is in `~/.ssh/authorized_keys` on the VM |

Image rollback: `IMAGE_TAG=sha-<previous commit> docker compose -f docker-compose.yml -f deploy/compose/docker-compose.prod.yml up -d`.
Model rollback (no redeploy): `curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" localhost:8100/rollback` on the VM.

## Private tools (SSH tunnel)

Prometheus, Alertmanager, MLflow and the trainer API are not exposed publicly:

```bash
ssh -L 9090:localhost:9090 -L 9093:localhost:9093 -L 5000:localhost:5000 -L 8100:localhost:8100 azureuser@$IP
# then open http://localhost:9090, :9093, :5000 (MLflow UI) and :8100/status
```

## Cost hygiene

`az vm deallocate -g escalation-rg -n escalation-vm` when not demoing; `az group delete -n escalation-rg`
when done.
