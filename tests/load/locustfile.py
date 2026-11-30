"""Load test for the API (Locust): does it meet its SLOs under concurrent traffic?

    pip install -r requirements-dev.txt
    # every simulated user shares one IP, so lift the per-client rate limit for a capacity test:
    RATE_LIMIT=100000/minute docker compose up -d api
    locust -f tests/load/locustfile.py --host http://127.0.0.1:8001 --headless -u 20 -r 5 -t 1m

Or open http://localhost:8089 without --headless for the live web UI. The run exits non-zero when the
SLOs from deploy/compose/prometheus/slo.yml are missed (p95 > 500 ms or > 0.5% errors), so it can
serve as a performance gate in CI or before a release.
"""
import random

from locust import HttpUser, between, events, task

QUERIES = [
    "I want to talk to a real person", "where is my order", "how do I get a refund",
    "cancel my subscription please", "the app keeps crashing", "change my delivery address",
    "pls i need human asap", "wat r ur opening hours", "my payment failed twice", "track order 12345",
]


class SupportUser(HttpUser):
    wait_time = between(0.5, 2)          # think time between a user's requests

    @task(6)
    def escalation(self):
        self.client.post("/v1/escalation", json={"query": random.choice(QUERIES), "explain": False},
                         name="/v1/escalation")

    @task(2)
    def escalation_with_explanation(self):   # occlusion explanation = ~10x the model calls
        self.client.post("/v1/escalation", json={"query": random.choice(QUERIES), "explain": True},
                         name="/v1/escalation (explain)")

    @task(2)
    def chat(self):
        self.client.post("/v1/chat", json={"query": random.choice(QUERIES)}, name="/v1/chat")

    @task(1)
    def model_info(self):
        self.client.get("/v1/model", name="/v1/model")


@events.quitting.add_listener
def slo_gate(environment, **_):
    stats = environment.stats.total
    p95, fail_ratio = stats.get_response_time_percentile(0.95), stats.fail_ratio
    ok = p95 <= 500 and fail_ratio <= 0.005
    print(f"SLO gate: p95={p95:.0f} ms (<=500), errors={fail_ratio:.2%} (<=0.5%) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        environment.process_exit_code = 1
