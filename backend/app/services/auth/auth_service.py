"""auth_service.py — Register, login, refresh logic backed by MongoDB."""
from __future__ import annotations
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.app.core.security import hash_password, verify_password, create_access_token, create_refresh_token

logger = logging.getLogger(__name__)
_COLLECTION = "users"


def _db():
    from backend.app.db.mongodb import get_db
    return get_db()[_COLLECTION]


async def register(email: str, password: str, full_name: str = "") -> dict[str, Any] | None:
    """Create a new user. Returns user doc or None on duplicate/error."""
    try:
        existing = await _db().find_one({"email": email})
        if existing:
            return None  # duplicate
        user_id = str(uuid.uuid4())
        doc = {
            "id": user_id,
            "email": email,
            "hashed_password": hash_password(password),
            "full_name": full_name,
            "role": "user",
            "created_at": datetime.now(timezone.utc),
        }
        await _db().insert_one(doc)
        doc.pop("_id", None)
        doc.pop("hashed_password", None)
        return doc
    except Exception as exc:
        logger.warning("register failed: %s", exc)
        return None


async def login(email: str, password: str) -> dict[str, Any] | None:
    """Verify credentials. Returns token dict or None."""
    try:
        user = await _db().find_one({"email": email})
        if not user:
            return None
        if not verify_password(password, user["hashed_password"]):
            return None
        uid = user["id"]
        return {
            "access_token": create_access_token(uid, {"role": user.get("role", "user"), "email": email}),
            "refresh_token": create_refresh_token(uid),
            "token_type": "bearer",
        }
    except Exception as exc:
        logger.warning("login failed: %s", exc)
        return None


async def refresh(refresh_token: str) -> dict[str, Any] | None:
    try:
        from backend.app.core.security import decode_token
        payload = decode_token(refresh_token)
        if payload.get("type") != "refresh":
            return None
        uid = payload["sub"]
        user = await _db().find_one({"id": uid})
        if not user:
            return None
        return {
            "access_token": create_access_token(uid, {"role": user.get("role", "user")}),
            "refresh_token": create_refresh_token(uid),
            "token_type": "bearer",
        }
    except Exception as exc:
        logger.warning("refresh failed: %s", exc)
        return None
