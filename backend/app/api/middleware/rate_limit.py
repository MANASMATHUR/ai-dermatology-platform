"""rate_limit.py — Sliding-window rate limit hook (Redis-backed, memory fallback)."""
from __future__ import annotations
import time
import logging
from collections import defaultdict, deque
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger("api.rate_limit")

# In-memory fallback store: {key: deque of timestamps}
_MEMORY: dict[str, deque] = defaultdict(deque)

# Default limits
DEFAULT_REQUESTS = 60
DEFAULT_WINDOW_SECONDS = 60


def _client_key(scope: Scope) -> str:
    headers = Headers(scope=scope)
    forwarded = headers.get("X-Forwarded-For")
    client = scope.get("client")
    ip = forwarded.split(",")[0].strip() if forwarded else (client[0] if client else "unknown")
    return f"rl:{ip}"


def _check_memory(key: str, limit: int, window: int) -> bool:
    """Returns True if request is allowed."""
    now = time.monotonic()
    q = _MEMORY[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def _check_redis(key: str, limit: int, window: int) -> bool:
    try:
        from backend.app.core.config import settings
        if settings.is_test:
            return _check_memory(key, limit, window)
        import redis

        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.5, socket_timeout=0.5)
        pipe = r.pipeline()
        now_ms = int(time.time() * 1000)
        pipe.zremrangebyscore(key, 0, now_ms - window * 1000)
        pipe.zcard(key)
        pipe.zadd(key, {str(now_ms): now_ms})
        pipe.expire(key, window + 1)
        _, count, *_ = pipe.execute()
        return count < limit
    except Exception:
        return _check_memory(key, limit, window)


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp, requests_per_window: int = DEFAULT_REQUESTS, window_seconds: int = DEFAULT_WINDOW_SECONDS):
        self.app = app
        self.limit = requests_per_window
        self.window = window_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Skip rate limiting for health checks
        if scope.get("path") in ("/health", "/api/v1/health", "/"):
            await self.app(scope, receive, send)
            return

        key = _client_key(scope)
        allowed = _check_redis(key, self.limit, self.window)
        if not allowed:
            logger.warning("Rate limit exceeded: %s", key)
            response = JSONResponse(
                status_code=429,
                content={"status": "error", "reason": "rate_limit_exceeded", "retry_after_seconds": self.window},
                headers={"Retry-After": str(self.window)},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
