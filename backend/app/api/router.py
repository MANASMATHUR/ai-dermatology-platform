"""router.py — Central API v1 router. Only includes routes with implementations."""
from __future__ import annotations
from fastapi import APIRouter

from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_status import router as model_status_router
from backend.app.api.v1.router import api_router as api_v1_router
from backend.app.api.routes.realtime_scan import router as realtime_scan_router
from backend.app.api.routes.scan_history import router as scan_history_router
from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.users import router as users_router
from backend.app.api.routes.user_profile import router as user_profile_router
from backend.app.api.routes.skin_profile import router as skin_profile_router
from backend.app.api.routes.health_history import router as health_history_router
from backend.app.api.routes.allergies import router as allergies_router
from backend.app.api.routes.medications import router as medications_router
from backend.app.api.routes.lifestyle import router as lifestyle_router
from backend.app.api.routes.face_scan import router as face_scan_router
from backend.app.api.routes.analysis import router as analysis_router
from backend.app.api.routes.skin_journey import router as skin_journey_router

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(model_status_router)
api_router.include_router(api_v1_router)
api_router.include_router(realtime_scan_router)
api_router.include_router(scan_history_router)
api_router.include_router(auth_router)
api_router.include_router(users_router)
api_router.include_router(user_profile_router)
api_router.include_router(skin_profile_router)
api_router.include_router(health_history_router)
api_router.include_router(allergies_router)
api_router.include_router(medications_router)
api_router.include_router(lifestyle_router)
api_router.include_router(face_scan_router)
api_router.include_router(analysis_router)
api_router.include_router(skin_journey_router)
