"""users.py — User account CRUD routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.user_schema import UserOut, UserUpdate
from backend.app.services.users import user_service

router = APIRouter(prefix="/api/v1/users", tags=["users"])


@router.get("/me", response_model=UserOut)
async def get_me(current_user: dict = Depends(get_current_user)):
    user = await user_service.get_user(current_user["sub"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.patch("/me", response_model=UserOut)
async def update_me(body: UserUpdate, current_user: dict = Depends(get_current_user)):
    updated = await user_service.update_user(current_user["sub"], body.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="User not found")
    return updated


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_me(current_user: dict = Depends(get_current_user)):
    deleted = await user_service.delete_user(current_user["sub"])
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found")
