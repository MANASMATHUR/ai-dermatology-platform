"""otp_service.py — OTP generation/verification stub (Redis-backed when available)."""
from __future__ import annotations
import random
import logging

logger = logging.getLogger(__name__)


def generate_otp(length: int = 6) -> str:
    return "".join(str(random.randint(0, 9)) for _ in range(length))


async def store_otp(key: str, otp: str, ttl: int = 300) -> bool:
    try:
        from backend.app.db.redis_client import cache_set
        return await cache_set(f"otp:{key}", otp, ttl)
    except Exception:
        return False


async def verify_otp(key: str, otp: str) -> bool:
    try:
        from backend.app.db.redis_client import cache_get, cache_delete
        stored = await cache_get(f"otp:{key}")
        if stored == otp:
            await cache_delete(f"otp:{key}")
            return True
        return False
    except Exception:
        return False
