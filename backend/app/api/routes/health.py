"""health.py — /api/v1/health, /api/v1/cache/status, /api/v1/database/status endpoints."""
from __future__ import annotations
import asyncio
import logging
from typing import Any

import httpx
import redis.asyncio as aioredis
from fastapi import APIRouter
from motor.motor_asyncio import AsyncIOMotorClient

from backend.app.core.config import settings

logger = logging.getLogger("api.health")
router = APIRouter(prefix="/api/v1", tags=["health"])


async def _check_mongodb() -> dict[str, Any]:
    try:
        client = AsyncIOMotorClient(settings.MONGODB_URL, serverSelectionTimeoutMS=2000)
        await asyncio.wait_for(client.admin.command("ping"), timeout=2)
        return {"status": "ok"}
    except Exception as exc:
        logger.warning("MongoDB health check failed: %s", exc)
        return {"status": "unreachable", "detail": str(exc)[:120]}


async def _check_redis() -> dict[str, Any]:
    try:
        r = aioredis.from_url(settings.REDIS_URL, socket_connect_timeout=2)
        await r.ping()
        await r.aclose()
        return {"status": "ok"}
    except Exception as exc:
        logger.warning("Redis health check failed: %s", exc)
        return {"status": "unreachable", "detail": str(exc)[:120]}


async def _check_supabase() -> dict[str, Any]:
    if not settings.SUPABASE_URL:
        return {"status": "not_configured"}
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(settings.SUPABASE_URL)
        return {"status": "ok" if resp.status_code < 500 else "error"}
    except Exception as exc:
        logger.warning("Supabase health check failed: %s", exc)
        return {"status": "unreachable", "detail": str(exc)[:120]}


@router.get("/health", summary="Full dependency health check")
async def health():
    """Check reachability of MongoDB, Redis, and Supabase. No secrets returned."""
    mongo, redis_r, supabase = await asyncio.gather(
        _check_mongodb(), _check_redis(), _check_supabase()
    )
    services = {"mongodb": mongo, "redis": redis_r, "supabase": supabase}
    overall = "ok" if all(v["status"] == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}


@router.get("/cache/status", summary="Redis cache status")
async def cache_status():
    """Check Redis cache connectivity and report basic stats."""
    result = await _check_redis()
    if result["status"] != "ok":
        return {"status": "unavailable", "detail": result.get("detail")}
    try:
        r = aioredis.from_url(settings.REDIS_URL, socket_connect_timeout=2)
        info = await r.info("memory")
        await r.aclose()
        return {
            "status": "ok",
            "used_memory_human": info.get("used_memory_human"),
            "maxmemory_human": info.get("maxmemory_human"),
        }
    except Exception as exc:
        return {"status": "ok", "detail": f"Stats unavailable: {exc}"}


@router.get("/database/status", summary="MongoDB database status")
async def database_status():
    """Check MongoDB connectivity and report basic server info."""
    result = await _check_mongodb()
    if result["status"] != "ok":
        return {"status": "unavailable", "detail": result.get("detail")}
    try:
        client = AsyncIOMotorClient(settings.MONGODB_URL, serverSelectionTimeoutMS=2000)
        info = await asyncio.wait_for(client.admin.command("serverStatus"), timeout=2)
        return {
            "status": "ok",
            "version": info.get("version"),
            "uptime_seconds": info.get("uptime"),
        }
    except Exception as exc:
        return {"status": "ok", "detail": f"Stats unavailable: {exc}"}
