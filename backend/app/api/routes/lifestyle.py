"""lifestyle.py — Lifestyle and budget preference routes."""
from __future__ import annotations
from pydantic import BaseModel
from fastapi import APIRouter, Depends
from typing import Any

from backend.app.api.deps import get_current_user
from backend.app.services.users import lifestyle_service, budget_preference_service

router = APIRouter(prefix="/api/v1/users/me", tags=["lifestyle"])


class LifestyleUpdate(BaseModel):
    sleep_hours: float | None = None
    stress_level: str | None = None   # low, medium, high
    exercise_frequency: str | None = None
    diet_type: str | None = None
    water_intake_liters: float | None = None
    smoking: bool | None = None
    alcohol: bool | None = None


class BudgetUpdate(BaseModel):
    monthly_budget_inr: float | None = None
    preferred_brands: list[str] | None = None
    avoid_brands: list[str] | None = None
    prefer_natural: bool | None = None


@router.get("/lifestyle")
async def get_lifestyle(current_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    return await lifestyle_service.get_lifestyle(current_user["sub"])


@router.put("/lifestyle")
async def upsert_lifestyle(body: LifestyleUpdate, current_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    return await lifestyle_service.upsert_lifestyle(current_user["sub"], body.model_dump(exclude_none=True))


@router.get("/budget-preferences")
async def get_budget(current_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    return await budget_preference_service.get_budget(current_user["sub"])


@router.put("/budget-preferences")
async def upsert_budget(body: BudgetUpdate, current_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    return await budget_preference_service.upsert_budget(current_user["sub"], body.model_dump(exclude_none=True))
