"""user_profile.py — User profile CRUD routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.profile_schema import ProfileOut, ProfileUpdate
from backend.app.services.users import profile_service

router = APIRouter(prefix="/api/v1/users/me/profile", tags=["user-profile"])


@router.get("", response_model=ProfileOut)
async def get_profile(current_user: dict = Depends(get_current_user)):
    return await profile_service.get_profile(current_user["sub"])


@router.put("", response_model=ProfileOut)
async def upsert_profile(body: ProfileUpdate, current_user: dict = Depends(get_current_user)):
    return await profile_service.upsert_profile(current_user["sub"], body.model_dump(exclude_none=True))
