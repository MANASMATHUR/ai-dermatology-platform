"""Central v1 API router — compose versioned endpoints here."""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1.product_analyzer import (
    reminder_router,
    routine_router,
    router as product_analyzer_router,
    shelf_router,
)
from backend.app.api.v1.assistant import router as assistant_router
from backend.app.api.v1.endpoints.skin_analysis import router as skin_analysis_router

api_router = APIRouter()
api_router.include_router(skin_analysis_router)
api_router.include_router(assistant_router)
api_router.include_router(product_analyzer_router)
api_router.include_router(shelf_router)
api_router.include_router(routine_router)
api_router.include_router(reminder_router)
