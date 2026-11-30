"""Protecting the API: rate limits, API keys, load shedding, request size and security headers.

Order of defence for a request to /v1/*:
  1. load shedding    more than MAX_INFLIGHT requests already running -> 503 + Retry-After at once.
                      Failing fast keeps latency flat for the requests we do accept, instead of
                      every request slowing down until all of them time out.
  2. size limit       body over MAX_BODY_BYTES -> 413 before it is parsed.
  3. API key          if API_KEYS is set, a valid X-API-Key is required (401). Unset = open demo.
  4. rate limit       RATE_LIMIT per client (API key if given, else IP) -> 429 + Retry-After and
                      X-RateLimit-* headers. Sliding-window counter from the `limits` library via slowapi.
                      Storage is in memory (per process); set RATE_LIMIT_STORAGE_URI=redis://... when
                      running several replicas so they share one budget.
Every response also gets standard security headers; the UI page gets a Content-Security-Policy.

Behind Caddy the client IP comes from X-Forwarded-For, which uvicorn only trusts with --proxy-headers
(see the Dockerfile); otherwise every user would share the proxy's IP and one budget.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.serving.settings import get_settings

REJECTED = Counter("support_requests_rejected_total", "Requests refused before reaching the model", ["reason"])
INFLIGHT = Gauge("support_requests_inflight", "Requests to /v1/* currently being handled")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",        # don't let browsers guess content types
    "X-Frame-Options": "DENY",                  # no embedding in iframes (clickjacking)
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
# the UI is one self-contained page with inline JS/CSS; everything else it may load comes from us
UI_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
          "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")


def client_key(request: Request) -> str:
    """Rate-limit identity: the API key (hashed, never stored raw) when sent, else the client IP."""
    key = request.headers.get("x-api-key")
    if key:
        return "key:" + hashlib.sha256(key.encode()).hexdigest()[:16]
    return "ip:" + get_remote_address(request)


_settings = get_settings()
limiter = Limiter(key_func=client_key, storage_uri=_settings.rate_limit_storage_uri,
                  strategy="sliding-window-counter", headers_enabled=True,
                  enabled=_settings.rate_limit_enabled)


def RATE_LIMIT() -> str:            # noqa: N802 - used like a constant in @limiter.limit(RATE_LIMIT)
    """Read per request, so the limit can change with the settings (e.g. "60/minute", "10/second")."""
    return get_settings().rate_limit


def rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    REJECTED.labels("rate_limit").inc()
    response = JSONResponse({"detail": f"rate limit exceeded: {exc.detail}"}, status_code=429)
    return request.app.state.limiter._inject_headers(response, request.state.view_rate_limit)   # Retry-After


def require_api_key(request: Request) -> None:
    """FastAPI dependency for /v1/*. No-op unless API_KEYS is configured."""
    keys = get_settings().api_key_list
    if not keys:
        return
    given = request.headers.get("x-api-key") or ""
    if not any(hmac.compare_digest(given, k) for k in keys):     # constant time, like the admin token
        REJECTED.labels("auth").inc()
        raise HTTPException(401, "missing or invalid X-API-Key", headers={"WWW-Authenticate": "ApiKey"})


class LoadShedder:
    """Caps concurrent /v1/* requests. Not a queue: over the cap we answer 503 straight away."""

    def __init__(self, max_inflight: int):
        self.max_inflight, self.inflight = max_inflight, 0
        self._lock = asyncio.Lock()

    async def try_enter(self) -> bool:
        async with self._lock:
            if self.inflight >= self.max_inflight:
                return False
            self.inflight += 1
            INFLIGHT.set(self.inflight)
            return True

    async def leave(self) -> None:
        async with self._lock:
            self.inflight -= 1
            INFLIGHT.set(self.inflight)


async def protect(request: Request, call_next, shedder: LoadShedder, max_body_bytes: int):
    """HTTP middleware body: shedding + size limit for /v1/*, security headers for everything."""
    guarded = request.url.path.startswith("/v1/") and request.method == "POST"
    if guarded:
        if int(request.headers.get("content-length") or 0) > max_body_bytes:
            REJECTED.labels("too_large").inc()
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        if not await shedder.try_enter():
            REJECTED.labels("overloaded").inc()
            return JSONResponse({"detail": "server busy, retry shortly"}, status_code=503,
                                headers={"Retry-After": "1"})
    try:
        response = await call_next(request)
    finally:
        if guarded:
            await shedder.leave()
    response.headers.update(SECURITY_HEADERS)
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = UI_CSP
    return response
