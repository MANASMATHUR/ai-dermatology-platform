from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _col():
    from backend.app.db.mongodb import get_db
    return get_db()["budget_preferences"]


async def get_budget(user_id: str) -> dict[str, Any]:
    try:
        doc = await _col().find_one({"user_id": user_id}, {"_id": 0})
        return doc or {"user_id": user_id}
    except Exception as exc:
        logger.warning("get_budget failed: %s", exc)
        return {"user_id": user_id}


async def upsert_budget(user_id: str, data: dict) -> dict[str, Any]:
    try:
        data["user_id"] = user_id
        await _col().update_one({"user_id": user_id}, {"$set": data}, upsert=True)
        return await get_budget(user_id)
    except Exception as exc:
        logger.warning("upsert_budget failed: %s", exc)
        return {"user_id": user_id}
