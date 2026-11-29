# Kubernetes runbook

Plain kustomize manifests, tested on minikube. The same base runs on any cluster.

```
base/                 Deployment, Service, ConfigMap, HPA, PDB, Namespace
components/
  servicemonitor/     optional: needs the ServiceMonitor CRD (kube-prometheus-stack)
overlays/
  minikube/           1 replica, NodePort, imagePullPolicy Never
  production/         EXAMPLE only: GHCR image, 3 replicas, nginx Ingress
```

The ServiceMonitor is a separate component because `kubectl apply` fails on a kind whose CRD
isn't installed. Install the monitoring stack first, then enable it.

## 1. Start minikube and build the image

The image bakes in `models/champion/`, so run `dvc repro` first.

```bash
minikube start --cpus 4 --memory 6g
minikube addons enable metrics-server      # the HPA needs it

docker build --target serve -t escalation-api:dev .
minikube image load escalation-api:dev     # no registry involved
```

## 2. Deploy

```bash
kubectl apply -k deploy/k8s/overlays/minikube
kubectl -n escalation rollout status deploy/escalation-api
kubectl -n escalation get pods,svc,hpa
```

Pods show `Running` but not `Ready` for ~20s while the model loads; that is normal.

## 3. Verify

```bash
kubectl -n escalation port-forward svc/escalation-api 8000:8000
# in another terminal
curl localhost:8000/healthz
curl localhost:8000/readyz
curl -X POST localhost:8000/v1/escalation -H "Content-Type: application/json" \
  -d '{"query": "I want a refund, this is the third time I am asking"}'
```

Or skip the port-forward: `minikube service escalation-api -n escalation --url`.

## 4. Monitoring (kube-prometheus-stack)

Commands only; Helm isn't installed on the dev machine.

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm install kps prometheus-community/kube-prometheus-stack -n monitoring --create-namespace
```

The release name `kps` matters: the ServiceMonitor carries the label `release: kps`, which is how
the stack's Prometheus finds it. If you pick another name, edit
`components/servicemonitor/servicemonitor.yaml`.

Then uncomment the `components:` block in `overlays/minikube/kustomization.yaml` and re-apply:

```bash
kubectl apply -k deploy/k8s/overlays/minikube
kubectl -n monitoring port-forward svc/kps-kube-prometheus-stack-prometheus 9090:9090   # Status > Targets
kubectl -n monitoring port-forward svc/kps-grafana 3000:80
```

Grafana login: user `admin`, password from
`kubectl -n monitoring get secret kps-grafana -o jsonpath="{.data.admin-password}" | base64 -d`.

Dashboards: in Grafana go to Dashboards > New > Import and upload each JSON from
`deploy/compose/grafana/dashboards/`. The stack's default Prometheus datasource is used; if a
dashboard asks for a datasource, pick "Prometheus". Loki panels will be empty unless you also
install Loki.

## Rollback

```bash
kubectl -n escalation rollout history deploy/escalation-api
kubectl -n escalation rollout undo deploy/escalation-api                  # previous revision
kubectl -n escalation rollout undo deploy/escalation-api --to-revision=2
```

With a registry image (production example) a rollback is just redeploying the previous tag.

## Scaling

```bash
kubectl -n escalation scale deploy/escalation-api --replicas=3   # the HPA may override this
kubectl -n escalation get hpa -w
```

The HPA targets 70% of the 500m CPU request, between 2 and 5 replicas (1 to 3 on minikube).
Generate load with the Locust file (D32) to watch it scale.

## Clean up

```bash
kubectl delete -k deploy/k8s/overlays/minikube
minikube stop
```
