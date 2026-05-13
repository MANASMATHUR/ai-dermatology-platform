"""consent_service.py — Privacy consent tracking (MongoDB-backed)."""
from __future__ import annotations
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


async def record_consent(user_id: str, consent_type: str, granted: bool) -> bool:
    try:
        from backend.app.db.mongodb import get_db
        doc = {
            "user_id": user_id,
            "consent_type": consent_type,
            "granted": granted,
            "recorded_at": datetime.now(timezone.utc),
        }
        await get_db()["consents"].insert_one(doc)
        return True
    except Exception as exc:
        logger.warning("consent record failed: %s", exc)
        return False


async def get_consents(user_id: str) -> list[dict]:
    try:
        from backend.app.db.mongodb import get_db
        cursor = get_db()["consents"].find({"user_id": user_id}, {"_id": 0})
        return await cursor.to_list(length=100)
    except Exception:
        return []
