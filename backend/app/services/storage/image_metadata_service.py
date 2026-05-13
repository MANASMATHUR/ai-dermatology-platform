"""image_metadata_service.py — Persist upload metadata to MongoDB (degrades gracefully in dev)."""
from __future__ import annotations
import logging
import time
from typing import Any

logger = logging.getLogger("storage.metadata")

COLLECTION_UPLOADS = "upload_metadata"


async def save_upload_metadata(metadata: dict[str, Any]) -> str | None:
    """
    Save upload metadata to MongoDB.
    Returns inserted id string, or None if MongoDB is unavailable.
    """
    doc = {**metadata, "created_at": metadata.get("created_at", time.time())}
    try:
        from backend.app.db.mongodb import get_db
        result = await get_db()[COLLECTION_UPLOADS].insert_one(doc)
        return str(result.inserted_id)
    except Exception as exc:
        logger.warning("MongoDB unavailable — upload metadata not persisted: %s", exc)
        return None


async def get_upload_metadata(upload_id: str) -> dict[str, Any] | None:
    try:
        from bson import ObjectId
        from backend.app.db.mongodb import get_db
        doc = await get_db()[COLLECTION_UPLOADS].find_one({"_id": ObjectId(upload_id)})
        if doc:
            doc["id"] = str(doc.pop("_id"))
        return doc
    except Exception as exc:
        logger.warning("get_upload_metadata failed: %s", exc)
        return None


async def get_user_uploads(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    try:
        from backend.app.db.mongodb import get_db
        from pymongo import DESCENDING
        cursor = (
            get_db()[COLLECTION_UPLOADS]
            .find({"user_id": user_id})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        docs = []
        async for doc in cursor:
            doc["id"] = str(doc.pop("_id"))
            docs.append(doc)
        return docs
    except Exception as exc:
        logger.warning("get_user_uploads failed: %s", exc)
        return []
