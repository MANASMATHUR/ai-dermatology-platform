"""mongodb.py — Async Motor MongoDB client with connection pool, retry, and index management."""
from __future__ import annotations
import asyncio
import logging
import copy
import uuid
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

from backend.app.core.config import settings

logger = logging.getLogger("db.mongodb")

# ── Singleton client ──────────────────────────────────────────────────────────
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None
_test_db: "_InMemoryMongoDatabase | None" = None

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


class _InsertOneResult:
    def __init__(self, inserted_id: str):
        self.inserted_id = inserted_id


class _DeleteResult:
    def __init__(self, deleted_count: int):
        self.deleted_count = deleted_count


class _InMemoryCursor:
    def __init__(self, docs: list[dict[str, Any]]):
        self._docs = [copy.deepcopy(doc) for doc in docs]

    def sort(self, key: str, direction: int = ASCENDING) -> "_InMemoryCursor":
        reverse = direction == DESCENDING
        self._docs.sort(key=lambda doc: _get_nested(doc, key) or 0, reverse=reverse)
        return self

    def skip(self, count: int) -> "_InMemoryCursor":
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int) -> "_InMemoryCursor":
        if count:
            self._docs = self._docs[:count]
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        return [copy.deepcopy(doc) for doc in (self._docs if length is None else self._docs[:length])]

    def __aiter__(self) -> "_InMemoryCursor":
        self._iter = iter(self._docs)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return copy.deepcopy(next(self._iter))
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _InMemoryCollection:
    def __init__(self):
        self._docs: list[dict[str, Any]] = []

    async def create_indexes(self, indexes: list[IndexModel]) -> list[str]:
        return [str(index.document.get("name", "")) for index in indexes]

    async def insert_one(self, doc: dict[str, Any]) -> _InsertOneResult:
        stored = copy.deepcopy(doc)
        inserted_id = str(stored.setdefault("_id", uuid.uuid4()))
        self._docs.append(stored)
        return _InsertOneResult(inserted_id)

    async def find_one(self, query: dict[str, Any], projection: dict[str, int] | None = None) -> dict[str, Any] | None:
        for doc in self._docs:
            if _matches(doc, query):
                return _project(doc, projection)
        return None

    def find(self, query: dict[str, Any] | None = None, projection: dict[str, int] | None = None) -> _InMemoryCursor:
        docs = [_project(doc, projection) for doc in self._docs if _matches(doc, query or {})]
        return _InMemoryCursor(docs)

    async def update_one(self, query: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> Any:
        for doc in self._docs:
            if _matches(doc, query):
                doc.update(copy.deepcopy(update.get("$set", {})))
                return type("UpdateResult", (), {"matched_count": 1, "modified_count": 1, "upserted_id": None})()
        if upsert:
            doc = copy.deepcopy(query)
            doc.update(copy.deepcopy(update.get("$set", {})))
            await self.insert_one(doc)
            return type("UpdateResult", (), {"matched_count": 0, "modified_count": 0, "upserted_id": doc.get("_id")})()
        return type("UpdateResult", (), {"matched_count": 0, "modified_count": 0, "upserted_id": None})()

    async def delete_one(self, query: dict[str, Any]) -> _DeleteResult:
        for index, doc in enumerate(self._docs):
            if _matches(doc, query):
                self._docs.pop(index)
                return _DeleteResult(1)
        return _DeleteResult(0)


class _InMemoryMongoDatabase:
    def __init__(self):
        self._collections: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = _InMemoryCollection()
        return self._collections[name]


def _get_nested(doc: dict[str, Any], key: str) -> Any:
    value: Any = doc
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _matches(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    return all(_get_nested(doc, key) == value for key, value in query.items())


def _project(doc: dict[str, Any], projection: dict[str, int] | None) -> dict[str, Any]:
    result = copy.deepcopy(doc)
    if projection and all(v == 0 for v in projection.values()):
        for key, include in projection.items():
            if include == 0:
                result.pop(key, None)
    return result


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
    global _db, _test_db
    if settings.is_test:
        if _test_db is None:
            _test_db = _InMemoryMongoDatabase()
        return _test_db  # type: ignore[return-value]
    if _db is None:
        _db = get_client()[settings.MONGODB_DB]
    return _db


async def ping() -> bool:
    """Return True if MongoDB is reachable."""
    if settings.is_test:
        return False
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
    if settings.is_test:
        return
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
