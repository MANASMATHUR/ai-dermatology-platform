"""main.py — FastAPI application entry point."""
from __future__ import annotations
import logging
import uvicorn
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from motor.motor_asyncio import AsyncIOMotorClient

from backend.app.core.config import settings
from backend.app.api.middleware.logging_middleware import LoggingMiddleware
from backend.app.api.middleware.rate_limit import RateLimitMiddleware
from backend.app.api.routes.skin_analysis import router as skin_analysis_router
from backend.app.api.routes.realtime_scan import router as realtime_scan_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_status import router as model_status_router
from backend.app.api.routes.scan_history import router as scan_history_router

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(name)s — %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Dermatology Backend (env=%s)", settings.ENVIRONMENT)
    # Ensure MongoDB indexes on startup (non-blocking if Mongo is unreachable)
    try:
        from backend.app.db.mongodb import ensure_indexes
        await ensure_indexes()
    except Exception as exc:
        logger.warning("MongoDB index setup skipped: %s", exc)
    yield
    # Graceful shutdown
    try:
        from backend.app.db.mongodb import close as mongo_close
        from backend.app.db.redis_client import close as redis_close
        await mongo_close()
        await redis_close()
    except Exception as exc:
        logger.warning("DB shutdown error: %s", exc)
    logger.info("Shutting down AI Dermatology Backend")


app = FastAPI(
    title="AI Dermatology Platform",
    description=(
        "AI-powered skin analysis backend. "
        "All outputs are AI-estimated visual indicators — not medical diagnoses."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ── Middleware (order matters: outermost first) ───────────────────────────────
app.add_middleware(LoggingMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_window=120, window_seconds=60)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production via settings
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(skin_analysis_router)
app.include_router(realtime_scan_router)
app.include_router(health_router)
app.include_router(model_status_router)
app.include_router(scan_history_router)


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["root"])
async def root():
    return {"status": "success", "message": "AI Dermatology Backend Running", "version": "1.0.0"}


# ── Legacy health (kept for backwards compat) ─────────────────────────────────
@app.get("/health", tags=["health"], include_in_schema=False)
async def legacy_health():
    return {"status": "healthy", "server": "running"}


# ── Config status (no secrets) ────────────────────────────────────────────────
@app.get("/api/v1/config-status", tags=["health"])
async def config_status():
    return {
        "mongodb_url_set": bool(settings.MONGODB_URL),
        "redis_url_set": bool(settings.REDIS_URL),
        "supabase_url_set": bool(settings.SUPABASE_URL),
        "supabase_key_set": bool(settings.SUPABASE_KEY),
        "environment": settings.ENVIRONMENT,
    }


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


if __name__ == "__main__":
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
