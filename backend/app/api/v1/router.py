"""Central v1 API router — compose versioned endpoints here."""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1.endpoints.skin_analysis import router as skin_analysis_router

api_router = APIRouter()
api_router.include_router(skin_analysis_router)
