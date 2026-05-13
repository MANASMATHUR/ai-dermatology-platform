"""user_service.py — User CRUD backed by MongoDB."""
from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _col():
    from backend.app.db.mongodb import get_db
    return get_db()["users"]


def _clean(doc: dict) -> dict:
    doc.pop("_id", None)
    doc.pop("hashed_password", None)
    return doc


async def get_user(user_id: str) -> dict[str, Any] | None:
    try:
        doc = await _col().find_one({"id": user_id})
        return _clean(doc) if doc else None
    except Exception as exc:
        logger.warning("get_user failed: %s", exc)
        return None


async def update_user(user_id: str, data: dict) -> dict[str, Any] | None:
    try:
        data.pop("hashed_password", None)
        await _col().update_one({"id": user_id}, {"$set": data})
        return await get_user(user_id)
    except Exception as exc:
        logger.warning("update_user failed: %s", exc)
        return None


async def delete_user(user_id: str) -> bool:
    try:
        result = await _col().delete_one({"id": user_id})
        return result.deleted_count > 0
    except Exception as exc:
        logger.warning("delete_user failed: %s", exc)
        return False
