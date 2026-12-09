# Architecture

How the parts fit together: what runs where, how a request is served, how a model gets to production and
back out, and what happens when a part fails. Each diagram renders on GitHub. Details live in the linked
docs; this page is the map.

| Read next | For |
| --- | --- |
| [`docs/contracts.md`](contracts.md) | API shapes, Redis keys, file ownership |
| [`docs/model.md`](model.md) | the model, its numbers, retraining and promotion |
| [`docs/ci_cd.md`](ci_cd.md) | CI jobs, the deploy pipeline, secrets |
| [`monitoring/README.md`](../monitoring/README.md) | Prometheus, Alertmanager, Grafana, the dispatcher |
| [`docs/runbook.md`](runbook.md) | what to do when something breaks |

## 1. The system at a glance

```mermaid
flowchart LR
    user(["Customer / demo user"])

    subgraph vercel["Vercel (production)"]
        ui["public/ UI<br/>static, CDN"]
        api["serving.app<br/>FastAPI function"]
    end

    subgraph state["Managed services"]
        redis[("Upstash Redis<br/>champion pointer, metrics,<br/>drift window, LLM caps")]
        mlflow[("DagsHub MLflow<br/>model registry")]
        dvc[("DagsHub DVC storage<br/>data, features, encoder")]
        openai["OpenAI<br/>optional reply polish"]
        langsmith["LangSmith<br/>LLM traces, optional"]
    end

    subgraph gh["GitHub"]
        ci["ci.yml<br/>gates every PR"]
        cd["cd.yml<br/>deploys main"]
        rt["retrain.yml<br/>retrain, promote, canary"]
        ghcr[("GHCR<br/>container image")]
    end

    subgraph mon["Monitoring (Docker, local)"]
        prom["Prometheus"]
        am["Alertmanager"]
        disp["dispatcher"]
        graf["Grafana"]
    end

    user --> ui --> api
    api <--> redis
    api -- "download champion head" --> mlflow
    api -. "if enabled" .-> openai
    api -. "traces, if enabled" .-> langsmith
    cd -- "bundle incl. encoder" --> vercel
    cd --> ghcr
    ci -- "dvc pull" --> dvc
    cd -- "dvc pull" --> dvc
    prom -- "GET /metrics (incl. drift gauges)" --> api
    prom --> am --> disp -- "repository_dispatch" --> rt
    prom --> graf
    rt -- "register, move alias" --> mlflow
    rt -- "write champion key" --> redis
    rt -- "canary: 100 requests" --> api
```

Two ideas carry the design:

- **Code and model ship separately.** A deploy (`cd.yml`) ships code and the query encoder. The model head is
  not in the bundle: the service downloads whichever version Redis `champion` names, and re-checks that key
  every 5 s. Promoting or rolling back a model is a registry + Redis change, with no redeploy.
- **Every change passes a gate before users see it.** PRs: CI gates. Deploys: smoke test after the
  production URL has moved, automatic rollback on failure. Models: promotion rule, then a live canary,
  automatic rollback on failure.

## 2. Serving one request

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser (public/ UI)
    participant A as serving.app
    participant H as HeadManager
    participant R as Upstash Redis
    participant M as MLflow registry
    participant O as OpenAI (optional)

    B->>A: POST /reply {query, fields}
    A->>H: current()
    alt more than 5 s since the last check
        H->>R: GET champion
        opt version changed (or first request)
            H->>M: download head of that version to /tmp
        end
    end
    H-->>A: head (version N)
    A->>A: ONNX encoder (int8 bge-small) -> embedding
    A->>A: head.score: KB retrieval, escalate?, intent
    A->>A: mock order tool (serving/tools.py), if the intent needs one
    A->>A: grounded template reply (always built)
    opt LLM enabled and under the daily / per-IP caps
        A->>O: rewrite the template using only retrieved facts
        O-->>A: polished reply (or timeout / error: keep the template)
    end
    A->>R: LPUSH window (drift row), HINCRBY metrics
    A-->>B: decision, probability, matches, reply, model version
```

Failure behaviour is built in: no head yet → `503 model not ready`; Redis down → the service still answers
(metrics, drift and the LLM path are skipped); OpenAI fails → the template reply, with `fallback_reason`.
See [section 7](#7-what-happens-when-a-part-fails).

## 3. From data to a production model (Phase 1 pipeline)

```mermaid
flowchart LR
    ingest["ingest<br/>Bitext dataset, pinned"] --> validate["validate<br/>Pandera schema gate"]
    validate --> split["split<br/>leak-free, grouped"]
    split --> kb["kb<br/>knowledge base"]
    split --> baseline["baseline<br/>BM25"]
    kb --> features["features<br/>bge-small embeddings"]
    split --> features
    features --> train["train<br/>retrieval head"]
    train --> evaluate["evaluate<br/>vs baseline + benchmark"]
    evaluate --> register["register<br/>MLflow version + champion"]
    split --> drift["drift<br/>simulated drifted data"]
```

All stages are in `dvc.yaml`; `dvc repro` rebuilds only what changed and `dvc.lock` pins every input and
output hash. `scripts/export_onnx.py` turns the encoder into the int8 ONNX file the service uses, and
`scripts/check_parity.py` proves it gives the same decisions as the training path.

## 4. Model lifecycle: registry aliases

```mermaid
stateDiagram-v2
    [*] --> Challenger: src.retrain registers a new version
    Challenger --> Champion: src.promote, the rule passes
    Challenger --> Rejected: src.promote, the rule fails
    Champion --> Archived: a newer champion is promoted
    Champion --> RolledBack: canary fails, src.rollback
    Archived --> Champion: src.rollback restores it
    Rejected --> [*]
    RolledBack --> [*]

    note right of Champion
        alias champion = stage Production
        Redis key champion = the same version
        the service follows it within 5 s
    end note
```

Promotion rule (`params.yaml` → `promote`), all three must hold, scored on test data never used in training:

| Check | Bound |
| --- | --- |
| clean test F1 | at least champion − 0.005 |
| clean test recall on R2 (payment issues, account deletion) | at least champion − 0.01 |
| drifted test F1 | at least champion + 0.01 |

## 5. Drift → retrain → promote → canary → rollback

```mermaid
sequenceDiagram
    autonumber
    participant T as Traffic (users / simulate_traffic.py)
    participant A as serving.app + Redis window
    participant P as Prometheus + Alertmanager
    participant D as dispatcher
    participant G as retrain.yml (GitHub Actions)
    participant M as MLflow registry
    participant R as Redis champion key

    T->>A: requests (each adds a row to the 200-row window)
    loop every scrape (60 s)
        P->>A: GET /metrics (app_drift_alert)
    end
    Note over A: alert = 50+ rows and (2+ features with PSI > 0.2<br/>or escalation rate moved > 10 points)
    P->>P: DriftDetected holds for 3 minutes
    P->>D: webhook (alerts labelled action=retrain)
    D->>G: repository_dispatch "drift-alert" (then 1 h cooldown)
    G->>M: retrain on train + feedback batch, register challenger
    G->>M: promote? challenger vs champion, clean + drifted test
    alt rule passes
        G->>M: alias champion -> challenger
        G->>R: champion = new version
        Note over A: service loads the new head within 5 s
        G->>A: canary: 100 labelled queries + /health version
        alt canary fails
            G->>M: src.rollback: previous version -> champion
            G->>R: champion = previous version
            Note over G: job ends red on purpose
        end
    else rule fails
        Note over G,M: challenger tagged rejected, production untouched
    end
```

The retraining data is a prepared, drifted feedback batch (`data/drift/`, built by the `drift` DVC stage).
`POST /feedback` rows are stored in Redis but are not used for training; see [`docs/model.md`](model.md).
Without the monitoring stack running, start the same loop by hand: Actions → retrain → Run workflow.

## 6. Code to production (CI/CD)

```mermaid
flowchart TD
    pr["Pull request"] --> ci{"ci.yml<br/>tests · data validation · model gate + parity<br/>head on 3.12 · serving + Vercel build<br/>Docker + smoke · prompt gate"}
    ci -- "report check green<br/>+ 1 approval" --> main["merge to main"]
    ci -- "any job red" --> blocked["merge blocked"]
    main --> cd["cd.yml: ci.yml again"]
    cd --> ghcr["ghcr: build image, smoke test, push"]
    cd --> rec["record the deployment production serves now"]
    rec --> dep["pull encoder, build bundle,<br/>vercel deploy --prebuilt --prod"]
    dep --> wait["wait until APP_URL points to<br/>the new deployment (max 3 min)"]
    wait --> smoke{"smoke test<br/>APP_URL"}
    smoke -- pass --> live["live"]
    smoke -- fail --> rb["restore the recorded deployment<br/>REST promote, then CLI rollback,<br/>then alias assignment"]
    rb --> verify["verify APP_URL serves it again"]
```

Production changes only through `cd.yml`: Vercel's Git auto-deploy is off, and `main` requires a PR, one
approval and the `report` check. Full details: [`docs/ci_cd.md`](ci_cd.md).

## 7. What happens when a part fails

| Failure | What users see | What recovers it |
| --- | --- | --- |
| Redis (Upstash) down | answers still work; `/health` says `degraded`; no metrics, drift rows or LLM replies | automatic when Redis returns |
| Registry unreachable at cold start | `503 model not ready` until the first download succeeds (retried every 10 s) | automatic; a warm instance keeps serving its loaded head |
| Registry unreachable later | nothing: the loaded head keeps serving | automatic |
| OpenAI error, timeout or cap hit | the template reply; `fallback_reason` says why | automatic, per request |
| LangSmith down or misconfigured | nothing: replies are unchanged, traces are dropped (each reply waits at most `LANGSMITH_FLUSH_S`) | automatic |
| Encoder file missing | `503 model not ready` | CI blocks it: `docker`, `serving-py312` and `deploy` pull the encoder and fail if it is missing |
| Bad code deploy | smoke test fails within minutes | `cd.yml` restores the previous deployment |
| Bad model promoted | canary fails | `retrain.yml` runs `src.rollback`; service switches back within 5 s |
| Monitoring stack off | nothing (it only watches) | start it again; retrain can be run by hand meanwhile |

## 8. Where things live

| Thing | Stored in | Versioned by |
| --- | --- | --- |
| Raw data, features, splits, drifted data | DagsHub DVC storage | `dvc.lock` hashes in git |
| ONNX encoder + tokenizer | DagsHub DVC storage (`serving/assets/*.dvc`) | the `.dvc` pointer + `encoder_meta.json` sha256 |
| Model heads | DagsHub MLflow (`escalation-model` versions) | registry version + alias `champion` |
| Which head production serves | Redis `champion` (mirrors the alias) | written by promote / rollback |
| Code, configs, prompts, UI | git | commits, PRs |
| Serving container | GHCR | image tag per commit |
| Secrets | GitHub Actions secrets, Vercel env, local `.env` files | never in git, images or logs |
