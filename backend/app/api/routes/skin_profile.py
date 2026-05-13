"""skin_profile.py — Skin profile CRUD routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.skin_profile_schema import SkinProfileOut, SkinProfileUpdate
from backend.app.services.users import skin_profile_service

router = APIRouter(prefix="/api/v1/users/me/skin-profile", tags=["skin-profile"])


@router.get("", response_model=SkinProfileOut)
async def get_skin_profile(current_user: dict = Depends(get_current_user)):
    return await skin_profile_service.get_skin_profile(current_user["sub"])


@router.put("", response_model=SkinProfileOut)
async def upsert_skin_profile(body: SkinProfileUpdate, current_user: dict = Depends(get_current_user)):
    return await skin_profile_service.upsert_skin_profile(current_user["sub"], body.model_dump(exclude_none=True))
