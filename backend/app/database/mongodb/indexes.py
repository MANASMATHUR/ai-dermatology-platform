"""indexes.py — MongoDB index definitions for all collections."""
from __future__ import annotations
import logging

from pymongo import ASCENDING, DESCENDING, IndexModel

from backend.app.db.mongodb import get_db

logger = logging.getLogger("database.mongodb.indexes")

# {collection: [IndexModel, ...]}
INDEXES: dict[str, list[IndexModel]] = {
    "users": [
        IndexModel([("email", ASCENDING)], unique=True),
        IndexModel([("created_at", DESCENDING)]),
    ],
    "skin_profiles": [
        IndexModel([("user_id", ASCENDING)], unique=True),
    ],
    "scan_reports": [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("request_id", ASCENDING)], unique=True),
    ],
    "scan_history": [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("session_id", ASCENDING)]),
    ],
    "products": [
        IndexModel([("name", ASCENDING)]),
        IndexModel([("brand", ASCENDING)]),
    ],
    "reviews": [
        IndexModel([("product_id", ASCENDING), ("created_at", DESCENDING)]),
    ],
    "inventory": [
        IndexModel([("user_id", ASCENDING)]),
    ],
    "chat_memory": [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
    ],
    "recommendation_history": [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
    ],
}


async def ensure_all_indexes() -> None:
    """Create all indexes. Safe to call on startup; logs warnings on failure."""
    db = get_db()
    for collection_name, indexes in INDEXES.items():
        try:
            await db[collection_name].create_indexes(indexes)
        except Exception as exc:
            logger.warning("Index creation failed for %s: %s", collection_name, exc)
