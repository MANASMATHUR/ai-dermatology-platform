"""health_checks.py — Aggregated health checks for all DB/storage services."""
from __future__ import annotations
import asyncio
import logging
from typing import Any

logger = logging.getLogger("db.health")


async def _check(name: str, fn) -> tuple[str, dict[str, Any]]:
    try:
        if asyncio.iscoroutinefunction(fn):
            ok = await fn()
        else:
            ok = await asyncio.get_event_loop().run_in_executor(None, fn)
        return name, {"status": "ok" if ok else "unreachable"}
    except Exception as exc:
        logger.warning("%s health check error: %s", name, exc)
        return name, {"status": "unreachable", "detail": str(exc)[:120]}


async def check_all() -> dict[str, Any]:
    """Run all service health checks concurrently. Never raises."""
    from backend.app.db.mongodb import ping as mongo_ping
    from backend.app.db.redis_client import ping as redis_ping
    from backend.app.db.postgres import ping as pg_ping
    from backend.app.db.supabase_client import ping as supabase_ping
    from backend.app.db.s3_client import ping as s3_ping
    from backend.app.db.cloudinary_client import ping as cloudinary_ping
    from backend.app.db.vector_client import ping as vector_ping

    results = await asyncio.gather(
        _check("mongodb", mongo_ping),
        _check("redis", redis_ping),
        _check("postgres", pg_ping),
        _check("supabase", supabase_ping),
        _check("s3", s3_ping),
        _check("cloudinary", cloudinary_ping),
        _check("vector_db", vector_ping),
    )

    services = dict(results)
    overall = "ok" if all(v["status"] == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}


async def check_required() -> dict[str, Any]:
    """Check only the core required services (MongoDB, Redis)."""
    from backend.app.db.mongodb import ping as mongo_ping
    from backend.app.db.redis_client import ping as redis_ping

    results = await asyncio.gather(
        _check("mongodb", mongo_ping),
        _check("redis", redis_ping),
    )
    services = dict(results)
    overall = "ok" if all(v["status"] == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}
