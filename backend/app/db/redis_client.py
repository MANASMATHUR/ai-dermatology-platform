"""redis_client.py — Async Redis client with TTL cache helpers and graceful degradation."""
from __future__ import annotations
import json
import logging
import time
from typing import Any

import redis.asyncio as aioredis
from redis.asyncio import Redis
from redis.exceptions import RedisError

from backend.app.core.config import settings

logger = logging.getLogger("db.redis")

_client: Redis | None = None
_memory_cache: dict[str, tuple[str, float | None]] = {}

DEFAULT_TTL = 300       # 5 minutes
SESSION_TTL = 600       # 10 minutes
INFERENCE_CACHE_TTL = 120  # 2 minutes


def get_client() -> Redis:
    global _client
    if _client is None:
        _client = aioredis.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=5,
            retry_on_timeout=True,
            max_connections=20,
        )
    return _client


def _memory_get_raw(key: str) -> str | None:
    item = _memory_cache.get(key)
    if item is None:
        return None
    raw, expires_at = item
    if expires_at is not None and expires_at <= time.monotonic():
        _memory_cache.pop(key, None)
        return None
    return raw


async def ping() -> bool:
    if settings.is_test:
        return False
    try:
        await get_client().ping()
        return True
    except (RedisError, Exception) as exc:
        logger.warning("Redis ping failed: %s", exc)
        return False


# ── JSON cache helpers ────────────────────────────────────────────────────────

async def cache_set(key: str, value: Any, ttl: int = DEFAULT_TTL) -> bool:
    """Serialise value to JSON and store with TTL. Returns False on failure."""
    if settings.is_test:
        _memory_cache[key] = (json.dumps(value, default=str), time.monotonic() + ttl)
        return True
    try:
        await get_client().setex(key, ttl, json.dumps(value, default=str))
        return True
    except (RedisError, Exception) as exc:
        logger.warning("cache_set failed key=%s: %s", key, exc)
        return False


async def cache_get(key: str) -> Any | None:
    """Retrieve and deserialise a cached JSON value. Returns None on miss or error."""
    if settings.is_test:
        raw = _memory_get_raw(key)
        return json.loads(raw) if raw is not None else None
    try:
        raw = await get_client().get(key)
        return json.loads(raw) if raw is not None else None
    except (RedisError, Exception) as exc:
        logger.warning("cache_get failed key=%s: %s", key, exc)
        return None


async def cache_delete(key: str) -> None:
    if settings.is_test:
        _memory_cache.pop(key, None)
        return
    try:
        await get_client().delete(key)
    except (RedisError, Exception) as exc:
        logger.warning("cache_delete failed key=%s: %s", key, exc)


async def cache_ttl(key: str) -> int:
    """Return remaining TTL in seconds, or -2 if key does not exist."""
    if settings.is_test:
        item = _memory_cache.get(key)
        if item is None:
            return -2
        _, expires_at = item
        return -1 if expires_at is None else max(0, int(expires_at - time.monotonic()))
    try:
        return await get_client().ttl(key)
    except (RedisError, Exception):
        return -2


# ── Session helpers ───────────────────────────────────────────────────────────

async def session_set(session_id: str, data: dict[str, Any], ttl: int = SESSION_TTL) -> bool:
    return await cache_set(f"session:{session_id}", data, ttl)


async def session_get(session_id: str) -> dict[str, Any] | None:
    return await cache_get(f"session:{session_id}")


async def session_delete(session_id: str) -> None:
    await cache_delete(f"session:{session_id}")


# ── Inference cache helpers ───────────────────────────────────────────────────

async def inference_cache_set(image_hash: str, result: dict[str, Any]) -> bool:
    return await cache_set(f"inference:{image_hash}", result, INFERENCE_CACHE_TTL)


async def inference_cache_get(image_hash: str) -> dict[str, Any] | None:
    return await cache_get(f"inference:{image_hash}")


# ── Background cleanup ────────────────────────────────────────────────────────

async def cleanup_expired_sessions(pattern: str = "session:*") -> int:
    """
    Scan for expired session keys and delete them.
    Redis TTL handles expiry automatically; this is a manual sweep for orphans.
    Returns count of keys deleted.
    """
    deleted = 0
    if settings.is_test:
        for key in list(_memory_cache):
            _memory_get_raw(key)
        return deleted
    try:
        r = get_client()
        async for key in r.scan_iter(match=pattern, count=100):
            ttl = await r.ttl(key)
            if ttl == -1:   # No TTL set — orphan
                await r.delete(key)
                deleted += 1
    except (RedisError, Exception) as exc:
        logger.warning("cleanup_expired_sessions failed: %s", exc)
    return deleted


async def close() -> None:
    global _client
    if settings.is_test:
        _client = None
        return
    if _client:
        await _client.aclose()
        _client = None
        logger.info("Redis connection closed")
