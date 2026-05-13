from __future__ import annotations
import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)


def _col():
    from backend.app.db.mongodb import get_db
    return get_db()["medications"]


async def list_medications(user_id: str) -> list[dict]:
    try:
        cursor = _col().find({"user_id": user_id}, {"_id": 0})
        return await cursor.to_list(length=200)
    except Exception as exc:
        logger.warning("list_medications failed: %s", exc)
        return []


async def add_medication(user_id: str, data: dict) -> dict[str, Any]:
    try:
        doc = {"id": str(uuid.uuid4()), "user_id": user_id, **data}
        await _col().insert_one(doc)
        doc.pop("_id", None)
        return doc
    except Exception as exc:
        logger.warning("add_medication failed: %s", exc)
        return {}


async def delete_medication(user_id: str, med_id: str) -> bool:
    try:
        r = await _col().delete_one({"id": med_id, "user_id": user_id})
        return r.deleted_count > 0
    except Exception as exc:
        logger.warning("delete_medication failed: %s", exc)
        return False
