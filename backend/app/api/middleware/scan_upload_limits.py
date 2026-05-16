"""Per-route rate limits and abuse heuristics for skin scan uploads (Redis with memory fallback)."""
from __future__ import annotations

import logging
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from backend.app.core.config import settings

logger = logging.getLogger("api.scan_upload_limits")

_MEMORY_SCAN: dict[str, deque] = defaultdict(deque)
_MEMORY_ABUSE: dict[str, deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def _memory_allow(key: str, limit: int, window: float, store: dict[str, deque]) -> bool:
    now = time.monotonic()
    q = store[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def _redis_sliding_allow(key: str, limit: int, window: int) -> bool:
    try:
        if settings.is_test:
            return _memory_allow(key, limit, float(window), _MEMORY_SCAN)
        import redis

        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.5, socket_timeout=0.5)
        now_ms = int(time.time() * 1000)
        pipe = r.pipeline()
        pipe.zremrangebyscore(key, 0, now_ms - window * 1000)
        pipe.zcard(key)
        _, count = pipe.execute()
        if int(count) >= limit:
            return False
        r.zadd(key, {str(now_ms): now_ms})
        r.expire(key, window + 1)
        return True
    except Exception:
        return _memory_allow(key, limit, float(window), _MEMORY_SCAN)


def enforce_scan_rate_limit(request: Request) -> None:
    """Stricter than global middleware for POST /api/v1/analyze/skin."""
    ip = _client_ip(request)
    key = f"rl:scan:{ip}"
    window = settings.SKIN_ANALYSIS_SCAN_WINDOW_SECONDS
    limit = settings.SKIN_ANALYSIS_SCAN_MAX_PER_WINDOW
    allowed = _redis_sliding_allow(key, limit, window)
    if not allowed:
        logger.warning("scan_rate_limited", extra={"ip_prefix": ip[:8]})
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many scan requests. Try again later.",
            headers={"Retry-After": str(window)},
        )


def enforce_large_upload_abuse(raw: bytes, request: Request) -> None:
    """Block clients that repeatedly send very large payloads within a window."""
    if len(raw) < settings.SKIN_ANALYSIS_LARGE_UPLOAD_MIN_BYTES:
        return
    ip = _client_ip(request)
    window = settings.SKIN_ANALYSIS_ABUSE_WINDOW_SECONDS
    limit = settings.SKIN_ANALYSIS_MAX_LARGE_UPLOADS_PER_WINDOW
    rk = f"abuse:large:{ip}"

    def bump_memory() -> bool:
        return _memory_allow(rk, limit, float(window), _MEMORY_ABUSE)

    try:
        if settings.is_test:
            if not bump_memory():
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many large uploads. Try again later.",
                    headers={"Retry-After": str(window)},
                )
            return
        import redis

        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=0.5, socket_timeout=0.5)
        now_ms = int(time.time() * 1000)
        pipe = r.pipeline()
        pipe.zremrangebyscore(rk, 0, now_ms - window * 1000)
        pipe.zcard(rk)
        _, count = pipe.execute()
        if int(count) >= limit:
            logger.warning("large_upload_abuse", extra={"ip_prefix": ip[:8]})
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many large uploads. Try again later.",
                headers={"Retry-After": str(window)},
            )
        r.zadd(rk, {str(now_ms): now_ms})
        r.expire(rk, window + 1)
    except HTTPException:
        raise
    except Exception:
        if not bump_memory():
            logger.warning("large_upload_abuse_mem", extra={"ip_prefix": ip[:8]})
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many large uploads. Try again later.",
                headers={"Retry-After": str(window)},
            )
