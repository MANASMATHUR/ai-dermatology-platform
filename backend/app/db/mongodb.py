"""mongodb.py — Async Motor MongoDB client with connection pool, retry, and index management."""
from __future__ import annotations
import asyncio
import logging
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

from backend.app.core.config import settings

logger = logging.getLogger("db.mongodb")

# ── Singleton client ──────────────────────────────────────────────────────────
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None

# Collection names
COLLECTION_REPORTS = "scan_reports"
COLLECTION_HISTORY = "scan_history"
COLLECTION_RECOMMENDATIONS = "recommendation_history"

# Indexes per collection
_INDEXES: dict[str, list[IndexModel]] = {
    COLLECTION_REPORTS: [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("request_id", ASCENDING)], unique=True),
        IndexModel([("created_at", DESCENDING)]),
    ],
    COLLECTION_HISTORY: [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("session_id", ASCENDING)]),
    ],
    COLLECTION_RECOMMENDATIONS: [
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)]),
    ],
}


def get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(
            settings.MONGODB_URL,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=10000,
            maxPoolSize=20,
            minPoolSize=2,
            retryWrites=True,
        )
    return _client


def get_db() -> AsyncIOMotorDatabase:
    global _db
    if _db is None:
        _db = get_client()[settings.MONGODB_DB]
    return _db


async def ping() -> bool:
    """Return True if MongoDB is reachable."""
    try:
        await asyncio.wait_for(get_client().admin.command("ping"), timeout=3)
        return True
    except (ConnectionFailure, ServerSelectionTimeoutError, asyncio.TimeoutError) as exc:
        logger.warning("MongoDB ping failed: %s", exc)
        return False
    except RuntimeError as exc:
        # Event loop was closed — reset singleton so next call gets a fresh client
        logger.warning("MongoDB ping RuntimeError (stale loop): %s", exc)
        global _client, _db
        _client = None
        _db = None
        return False


async def ensure_indexes() -> None:
    """Create all required indexes. Safe to call on startup."""
    db = get_db()
    for collection_name, indexes in _INDEXES.items():
        try:
            await db[collection_name].create_indexes(indexes)
            logger.info("Indexes ensured for collection: %s", collection_name)
        except (Exception, RuntimeError) as exc:
            logger.warning("Index creation failed for %s: %s", collection_name, exc)


async def close() -> None:
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        logger.info("MongoDB connection closed")
