from __future__ import annotations
from fastapi import APIRouter, HTTPException, status

from backend.app.api.schemas.auth_schema import RegisterRequest, LoginRequest, TokenResponse, RefreshRequest
from backend.app.services.auth import auth_service

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest):
    user = await auth_service.register(body.email, body.password, body.full_name)
    if user is None:
        raise HTTPException(status_code=409, detail="Email already registered")
    return {"success": True, "data": user}


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest):
    tokens = await auth_service.login(body.email, body.password)
    if tokens is None:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return tokens


@router.post("/refresh", response_model=TokenResponse)
async def refresh(body: RefreshRequest):
    tokens = await auth_service.refresh(body.refresh_token)
    if tokens is None:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    return tokens
