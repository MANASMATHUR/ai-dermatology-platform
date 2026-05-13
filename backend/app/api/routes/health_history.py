"""health_history.py — Health history CRUD routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.health_history_schema import HealthHistoryOut, HealthHistoryUpdate
from backend.app.services.users import health_history_service

router = APIRouter(prefix="/api/v1/users/me/health-history", tags=["health-history"])


@router.get("", response_model=HealthHistoryOut)
async def get_health_history(current_user: dict = Depends(get_current_user)):
    return await health_history_service.get_health_history(current_user["sub"])


@router.put("", response_model=HealthHistoryOut)
async def upsert_health_history(body: HealthHistoryUpdate, current_user: dict = Depends(get_current_user)):
    return await health_history_service.upsert_health_history(current_user["sub"], body.model_dump(exclude_none=True))
