# Documentation

Start with [Architecture](architecture.md) for the big picture. Every page renders its diagrams on GitHub.

| Doc | What it covers |
| --- | --- |
| [Architecture](architecture.md) | diagrams of the whole system: request path, model lifecycle, drift → retrain → rollback loop, CI/CD, failure modes |
| [End-to-end run](e2e_run.md) | step-by-step demo: canary, monitoring, drift alert, retrain loop, rollback drill, LLM traces |
| [Runbook](runbook.md) | what to do when something breaks; every incident fixed so far |
| [CI/CD](ci_cd.md) | every CI job, the deploy job step by step, secrets, branch protection |
| [Monitoring](../monitoring/README.md) | Prometheus, Alertmanager, Grafana, the drift-alert dispatcher |
| [Model](model.md) | the model, its numbers, registry, retraining and promotion |
| [Contracts](contracts.md) | API shapes, Redis keys, who owns which file |
| [Prompt gate](prompt_gate.md) | the 30-case gate for the LLM reply prompt |

Back to the [project README](../README.md).
