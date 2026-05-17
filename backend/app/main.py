"""main.py — FastAPI application entry point."""
from __future__ import annotations
import logging
import os
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import settings
from backend.app.core.logging import configure_logging
from backend.app.core.error_handlers import register_error_handlers
from backend.app.api.middleware.logging_middleware import LoggingMiddleware
from backend.app.api.middleware.rate_limit import RateLimitMiddleware
from backend.app.api.middleware.request_id import RequestIDMiddleware
from backend.app.api.middleware.security_headers import SecurityHeadersMiddleware
from backend.app.api.v1.router import api_router as api_v1_router
from backend.app.api.routes.realtime_scan import router as realtime_scan_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_status import router as model_status_router
from backend.app.api.routes.scan_history import router as scan_history_router
from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.users import router as users_router
from backend.app.api.routes.user_profile import router as user_profile_router
from backend.app.api.routes.skin_profile import router as skin_profile_router
from backend.app.api.routes.health_history import router as health_history_router
from backend.app.api.routes.allergies import router as allergies_router
from backend.app.api.routes.medications import router as medications_router
from backend.app.api.routes.lifestyle import router as lifestyle_router
from backend.app.api.routes.upload import router as upload_router
from backend.app.api.routes.face_scan import router as face_scan_router
from backend.app.api.routes.analysis import router as analysis_router
from backend.app.api.routes.skin_journey import router as skin_journey_router

_STORAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "storage")

configure_logging()
logger = logging.getLogger(__name__)

FRONTEND_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://0.0.0.0:5173",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Dermatology Backend (env=%s)", settings.ENVIRONMENT)
    if not settings.is_test and "PYTEST_CURRENT_TEST" not in os.environ:
        try:
            from backend.app.db.mongodb import ensure_indexes
            await ensure_indexes()
        except Exception as exc:
            logger.warning("MongoDB index setup skipped: %s", exc)
    yield
    try:
        from backend.app.db.mongodb import close as mongo_close
        from backend.app.db.redis_client import close as redis_close
        await mongo_close()
        await redis_close()
    except Exception as exc:
        logger.warning("DB shutdown error: %s", exc)
    logger.info("Shutting down AI Dermatology Backend")


_docs_url = "/docs" if settings.ENVIRONMENT != "production" else None
_redoc_url = "/redoc" if settings.ENVIRONMENT != "production" else None

app = FastAPI(
    title="AI Dermatology Platform",
    description=(
        "AI-powered skin analysis backend. "
        "All outputs are AI-estimated visual indicators — not medical diagnoses."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url=_docs_url,
    redoc_url=_redoc_url,
    openapi_url="/openapi.json",
)

# ── Error handlers ────────────────────────────────────────────────────────────
register_error_handlers(app)

# ── Middleware (outermost first) ──────────────────────────────────────────────
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(LoggingMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_window=120, window_seconds=60)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys([*settings.CORS_ORIGINS, *FRONTEND_CORS_ORIGINS])),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(api_v1_router)
app.include_router(realtime_scan_router)
app.include_router(health_router)
app.include_router(model_status_router)
app.include_router(scan_history_router)
app.include_router(auth_router)
app.include_router(users_router)
app.include_router(user_profile_router)
app.include_router(skin_profile_router)
app.include_router(health_history_router)
app.include_router(allergies_router)
app.include_router(medications_router)
app.include_router(lifestyle_router)
app.include_router(upload_router)
app.include_router(face_scan_router)
app.include_router(analysis_router)
app.include_router(skin_journey_router)

if os.path.isdir(_STORAGE_DIR):
    app.mount("/storage", StaticFiles(directory=_STORAGE_DIR), name="storage")


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["root"])
async def root():
    return {"status": "success", "message": "AI Dermatology Backend Running", "version": "1.0.0"}


# ── Legacy health (backwards compat) ─────────────────────────────────────────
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


if __name__ == "__main__":
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
