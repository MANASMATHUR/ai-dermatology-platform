"""cache_manager.py — Higher-level Redis cache manager built on db/redis_client."""
from __future__ import annotations
from backend.app.db.redis_client import (
    cache_set, cache_get, cache_delete, cache_ttl,
    session_set, session_get, session_delete,
    inference_cache_set, inference_cache_get,
    DEFAULT_TTL, SESSION_TTL, INFERENCE_CACHE_TTL,
)

__all__ = [
    "cache_set", "cache_get", "cache_delete", "cache_ttl",
    "session_set", "session_get", "session_delete",
    "inference_cache_set", "inference_cache_get",
    "DEFAULT_TTL", "SESSION_TTL", "INFERENCE_CACHE_TTL",
]
