"""Retry with backoff and the circuit breaker (src/common/resilience.py)."""
import httpx
import pytest

from src.common import resilience
from src.common.resilience import CircuitBreaker, is_transient, retrying


def status_error(code: int, headers=None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://llm/chat")
    return httpx.HTTPStatusError("boom", request=req, response=httpx.Response(code, headers=headers, request=req))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Record backoff waits instead of sleeping."""
    waits = []
    monkeypatch.setattr("tenacity.nap.time.sleep", waits.append)
    return waits


@pytest.mark.parametrize("exc, expected", [
    (httpx.ConnectError("refused"), True), (httpx.ReadTimeout("slow"), True),
    (status_error(503), True), (status_error(429), True),
    (status_error(400), False), (status_error(404), False), (ValueError("bad"), False),
])
def test_only_transient_errors_are_retried(exc, expected):
    assert is_transient(exc) is expected


def test_retries_then_succeeds(no_sleep):
    calls = []

    @retrying(attempts=4, base=0.5, cap=10)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectError("refused")
        return "ok"

    assert flaky() == "ok" and len(calls) == 3
    assert len(no_sleep) == 2 and all(0 <= w <= 10 for w in no_sleep)     # jittered, capped


def test_gives_up_and_reraises_the_last_error():
    @retrying(attempts=3)
    def down():
        raise httpx.ConnectError("refused")

    with pytest.raises(httpx.ConnectError):
        down()


def test_permanent_error_is_not_retried():
    calls = []

    @retrying(attempts=5)
    def bad_request():
        calls.append(1)
        raise status_error(400)

    with pytest.raises(httpx.HTTPStatusError):
        bad_request()
    assert len(calls) == 1


def test_retry_after_header_is_honoured(no_sleep):
    calls = []

    @retrying(attempts=2, cap=30)
    def throttled():
        calls.append(1)
        if len(calls) == 1:
            raise status_error(429, headers={"Retry-After": "7"})
        return "ok"

    assert throttled() == "ok" and no_sleep == [7.0]


def test_circuit_opens_half_opens_and_closes(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(resilience.time, "monotonic", lambda: now[0])
    changes = []
    b = CircuitBreaker("dep", failure_threshold=2, reset_timeout_s=30, on_change=changes.append)

    b.record_failure()
    assert b.allow()                                   # one failure: still closed
    b.record_failure()
    assert b.state == "open" and not b.allow()         # threshold reached: fail fast

    now[0] += 30                                       # reset timeout passed
    assert b.allow() and not b.allow()                 # exactly one trial call
    b.record_failure()                                 # trial failed -> open again
    assert b.state == "open"

    now[0] += 30
    assert b.allow()
    b.record_success()                                 # trial succeeded -> closed
    assert b.state == "closed" and b.allow()
    assert changes == ["open", "half_open", "open", "half_open", "closed"]
