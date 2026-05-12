"""rate_limit.py — Sliding-window rate limit hook (Redis-backed, memory fallback)."""
from __future__ import annotations
import time
import logging
from collections import defaultdict, deque
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

logger = logging.getLogger("api.rate_limit")

# In-memory fallback store: {key: deque of timestamps}
_MEMORY: dict[str, deque] = defaultdict(deque)

# Default limits
DEFAULT_REQUESTS = 60
DEFAULT_WINDOW_SECONDS = 60


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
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
        import redis
        from backend.app.core.config import settings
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


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, requests_per_window: int = DEFAULT_REQUESTS, window_seconds: int = DEFAULT_WINDOW_SECONDS):
        super().__init__(app)
        self.limit = requests_per_window
        self.window = window_seconds

    async def dispatch(self, request: Request, call_next) -> Response:
        # Skip rate limiting for health checks
        if request.url.path in ("/health", "/api/v1/health", "/"):
            return await call_next(request)

        key = _client_key(request)
        allowed = _check_redis(key, self.limit, self.window)
        if not allowed:
            logger.warning("Rate limit exceeded: %s", key)
            return JSONResponse(
                status_code=429,
                content={"status": "error", "reason": "rate_limit_exceeded", "retry_after_seconds": self.window},
                headers={"Retry-After": str(self.window)},
            )
        return await call_next(request)
