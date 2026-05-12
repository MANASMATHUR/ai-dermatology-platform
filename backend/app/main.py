from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import asyncio
import logging
import uvicorn

import httpx
import redis.asyncio as aioredis
from motor.motor_asyncio import AsyncIOMotorClient

from backend.app.core.config import settings
from backend.app.api.routes.realtime_scan import router as realtime_scan_router

logger = logging.getLogger(__name__)


# ==========================================
# Application Lifecycle
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(" Starting AI Dermatology Backend...")
    # Initialize AI models here later
    yield
    print(" Shutting down AI Dermatology Backend...")


# ==========================================
# FastAPI App Initialization
# ==========================================

app = FastAPI(
    title="AI Dermatology Platform",
    description="AI-powered skin analysis backend",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(realtime_scan_router)

# ==========================================
# CORS Configuration
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Root Endpoint
# ==========================================

@app.get("/")
async def root():
    return {"status": "success", "message": "AI Dermatology Backend Running", "version": "1.0.0"}


# ==========================================
# Legacy Health Check
# ==========================================

@app.get("/health")
async def health_check():
    return {"status": "healthy", "server": "running"}


# ==========================================
# API Status
# ==========================================

@app.get("/api/v1/status")
async def api_status():
    return {"api": "online", "ai_models": "not_loaded_yet"}


# ==========================================
# Config status (no secrets exposed)
# ==========================================

@app.get("/api/v1/config-status")
async def config_status():
    """Returns which config keys are set — never exposes values."""
    return {
        "mongodb_url_set": bool(settings.MONGODB_URL),
        "redis_url_set": bool(settings.REDIS_URL),
        "supabase_url_set": bool(settings.SUPABASE_URL),
        "supabase_key_set": bool(settings.SUPABASE_KEY),
        "environment": settings.ENVIRONMENT,
    }


# ==========================================
# Health endpoint with dependency status
# ==========================================

@app.get("/api/v1/health")
async def health():
    """Checks reachability of MongoDB, Redis, and Supabase. No secrets returned."""
    status: dict = {"status": "ok", "services": {}}

    # --- MongoDB ---
    try:
        client = AsyncIOMotorClient(settings.MONGODB_URL, serverSelectionTimeoutMS=2000)
        await asyncio.wait_for(client.admin.command("ping"), timeout=2)
        status["services"]["mongodb"] = "ok"
    except Exception as exc:
        logger.warning("MongoDB health check failed: %s", exc)
        status["services"]["mongodb"] = "unreachable"
        status["status"] = "degraded"

    # --- Redis ---
    try:
        r = aioredis.from_url(settings.REDIS_URL, socket_connect_timeout=2)
        await r.ping()
        await r.aclose()
        status["services"]["redis"] = "ok"
    except Exception as exc:
        logger.warning("Redis health check failed: %s", exc)
        status["services"]["redis"] = "unreachable"
        status["status"] = "degraded"

    # --- Supabase (URL reachability only) ---
    try:
        if settings.SUPABASE_URL:
            async with httpx.AsyncClient(timeout=3) as hclient:
                resp = await hclient.get(settings.SUPABASE_URL)
            status["services"]["supabase"] = "ok" if resp.status_code < 500 else "error"
        else:
            status["services"]["supabase"] = "not_configured"
    except Exception as exc:
        logger.warning("Supabase health check failed: %s", exc)
        status["services"]["supabase"] = "unreachable"
        status["status"] = "degraded"

    return status


# ==========================================
# Global Exception Handler
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


# ==========================================
# Run Locally
# ==========================================

if __name__ == "__main__":
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
