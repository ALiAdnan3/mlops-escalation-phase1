"""Resilience helpers for calls to other services: retries with backoff, and a circuit breaker.

Retry (tenacity)
    Only *transient* failures are retried: timeouts, connection errors, and HTTP 429/502/503/504.
    A 400 or 404 will fail the same way every time, so retrying it only adds load.
    Waits grow exponentially with "full jitter" (a random wait between 0 and the exponential cap),
    which stops many clients from retrying in lock-step after an outage (the AWS Architecture
    Blog's "Exponential Backoff and Jitter"). A server's Retry-After header wins when present.
    Every retry is logged, so retry storms are visible.

Circuit breaker
    After `failure_threshold` consecutive failures the breaker *opens*: callers skip the dependency
    at once instead of waiting on timeouts. After `reset_timeout_s` one trial call is let through
    (*half-open*); success closes the breaker, failure opens it again. The LLM client uses it, so a
    dead LLM costs one fast fallback rather than a 20 s timeout on every chat request.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

import httpx
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt, wait_random_exponential

log = logging.getLogger("resilience")

RETRYABLE_STATUS = {429, 502, 503, 504}


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):   # transport = connect/read/network
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return False


class _BackoffHonouringRetryAfter:
    """tenacity wait strategy: Retry-After (seconds) if the server sent one, else exponential + full jitter."""

    def __init__(self, base: float, cap: float):
        self.backoff = wait_random_exponential(multiplier=base, max=cap)
        self.cap = cap

    def __call__(self, state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, httpx.HTTPStatusError):
            header = exc.response.headers.get("retry-after", "")
            if header.isdigit():
                return min(float(header), self.cap)
        return self.backoff(state)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    log.warning("retrying %s (attempt %d) after %s: %s", getattr(state.fn, "__name__", "call"),
                state.attempt_number, type(exc).__name__, exc)


def retrying(attempts: int = 4, base: float = 0.5, cap: float = 10.0,
             when: Callable[[BaseException], bool] = is_transient):
    """Decorator: retry `when(exc)` failures up to `attempts` times in total, then re-raise the last error.

    Keep attempts x cap below the caller's own deadline, or the caller times out mid-backoff.
    """
    return retry(stop=stop_after_attempt(attempts), wait=_BackoffHonouringRetryAfter(base, cap),
                 retry=retry_if_exception(when), before_sleep=_log_retry, reraise=True)


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, name: str, failure_threshold: int = 5, reset_timeout_s: float = 30.0,
                 on_change: Callable[[str], None] | None = None):
        self.name, self.failure_threshold, self.reset_timeout_s = name, failure_threshold, reset_timeout_s
        self.on_change = on_change
        self._state, self._failures, self._opened_at, self._trial = self.CLOSED, 0, 0.0, False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._current()

    def allow(self) -> bool:
        """True if a call may go ahead. Half-open lets exactly one trial call through."""
        with self._lock:
            state = self._current()
            if state == self.CLOSED:
                return True
            if state == self.HALF_OPEN and not self._trial:
                self._trial = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures, self._trial = 0, False
            self._set(self.CLOSED)

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._current() == self.HALF_OPEN or self._failures >= self.failure_threshold:
                self._opened_at, self._trial = time.monotonic(), False
                self._set(self.OPEN)

    # the helpers below expect the caller to hold the lock
    def _current(self) -> str:
        if self._state == self.OPEN and time.monotonic() - self._opened_at >= self.reset_timeout_s:
            self._set(self.HALF_OPEN)
        return self._state

    def _set(self, state: str) -> None:
        if state != self._state:
            log.warning("circuit %s: %s -> %s", self.name, self._state, state)
            self._state = state
            if self.on_change:
                self.on_change(state)
