"""inference/cache.py — Redis-backed optional cache for skin analysis reports."""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_PREFIX = "skin_analysis:v2:"


def get_cached_analysis(key: str) -> dict[str, Any] | None:
    try:
        import redis
        from backend.app.core.config import settings

        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1)
        raw = r.get(f"{_PREFIX}{key}")
        return json.loads(raw) if raw else None
    except Exception as exc:
        logger.debug("cache get skipped: %s", exc)
        return None


def set_cached_analysis(key: str, value: dict[str, Any], ttl_seconds: int) -> None:
    try:
        import redis
        from backend.app.core.config import settings

        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1)
        r.setex(f"{_PREFIX}{key}", ttl_seconds, json.dumps(value, default=str))
    except Exception as exc:
        logger.debug("cache set skipped: %s", exc)
