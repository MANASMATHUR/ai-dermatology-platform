"""permissions.py — Role-based permission helpers."""
from __future__ import annotations
from enum import Enum
from fastapi import HTTPException, status


class Role(str, Enum):
    USER = "user"
    DOCTOR = "doctor"
    ADMIN = "admin"


def require_role(*roles: Role):
    """FastAPI dependency factory: raises 403 if the token payload lacks the required role."""
    def _check(payload: dict) -> dict:
        user_role = payload.get("role", Role.USER)
        if user_role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required role: {[r.value for r in roles]}",
            )
        return payload
    return _check


def is_admin(payload: dict) -> bool:
    return payload.get("role") == Role.ADMIN


def is_doctor(payload: dict) -> bool:
    return payload.get("role") in (Role.DOCTOR, Role.ADMIN)
