"""report_storage_service.py — MongoDB CRUD for scan reports and history."""
from __future__ import annotations
import logging
import time
from typing import Any

from pymongo import DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from backend.app.db.mongodb import get_db, COLLECTION_REPORTS, COLLECTION_HISTORY, COLLECTION_RECOMMENDATIONS

logger = logging.getLogger("storage.report")

# ── Serialisation safety ──────────────────────────────────────────────────────

def _sanitise(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip non-serialisable types before storing. Preserves numeric types."""
    import numpy as np

    def _convert(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: _convert(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_convert(i) for i in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, float) and v != v:  # NaN
            return None
        return v

    return _convert(doc)


def _strip_id(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert MongoDB _id to string id for API responses."""
    if doc and "_id" in doc:
        doc["id"] = str(doc.pop("_id"))
    return doc


# ── Report CRUD ───────────────────────────────────────────────────────────────

async def save_report(report: dict[str, Any]) -> str | None:
    if not report.get("request_id"):
        logger.warning("save_report: missing request_id")
        return None
    doc = _sanitise(report)
    doc.setdefault("created_at", time.time())
    try:
        result = await get_db()[COLLECTION_REPORTS].insert_one(doc)
        logger.info("Report saved: request_id=%s id=%s", doc["request_id"], result.inserted_id)
        return str(result.inserted_id)
    except DuplicateKeyError:
        logger.warning("Duplicate report: request_id=%s", doc.get("request_id"))
        return None
    except (PyMongoError, RuntimeError) as exc:
        logger.error("save_report failed: %s", exc)
        return None


async def get_report(request_id: str) -> dict[str, Any] | None:
    """Retrieve a report by request_id."""
    try:
        doc = await get_db()[COLLECTION_REPORTS].find_one({"request_id": request_id})
        return _strip_id(doc) if doc else None
    except (PyMongoError, RuntimeError) as exc:
        logger.error("get_report failed: %s", exc)
        return None


async def get_user_reports(
    user_id: str,
    limit: int = 20,
    skip: int = 0,
) -> list[dict[str, Any]]:
    """Return paginated reports for a user, newest first."""
    try:
        cursor = (
            get_db()[COLLECTION_REPORTS]
            .find({"metadata.user_id": user_id})
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return [_strip_id(doc) async for doc in cursor]
    except (PyMongoError, RuntimeError) as exc:
        logger.error("get_user_reports failed user=%s: %s", user_id, exc)
        return []


async def delete_report(request_id: str) -> bool:
    try:
        result = await get_db()[COLLECTION_REPORTS].delete_one({"request_id": request_id})
        return result.deleted_count > 0
    except (PyMongoError, RuntimeError) as exc:
        logger.error("delete_report failed: %s", exc)
        return False


# ── Scan history ──────────────────────────────────────────────────────────────

async def save_scan_history_entry(entry: dict[str, Any]) -> str | None:
    """Save a lightweight scan history entry (subset of full report)."""
    doc = _sanitise(entry)
    doc.setdefault("created_at", time.time())
    try:
        result = await get_db()[COLLECTION_HISTORY].insert_one(doc)
        return str(result.inserted_id)
    except (PyMongoError, RuntimeError) as exc:
        logger.error("save_scan_history_entry failed: %s", exc)
        return None


async def get_scan_history(
    user_id: str,
    limit: int = 50,
    skip: int = 0,
) -> list[dict[str, Any]]:
    """Return paginated scan history for a user."""
    try:
        cursor = (
            get_db()[COLLECTION_HISTORY]
            .find({"user_id": user_id})
            .sort("created_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return [_strip_id(doc) async for doc in cursor]
    except (PyMongoError, RuntimeError) as exc:
        logger.error("get_scan_history failed user=%s: %s", user_id, exc)
        return []


async def get_skin_progress(user_id: str, limit: int = 30) -> list[dict[str, Any]]:
    try:
        cursor = (
            get_db()[COLLECTION_HISTORY]
            .find(
                {"user_id": user_id},
                {
                    "created_at": 1,
                    "acne_score": 1,
                    "pigmentation_score": 1,
                    "redness_score": 1,
                    "texture_score": 1,
                    "aging_score": 1,
                    "skin_type": 1,
                    "fitzpatrick_type": 1,
                    "scan_quality.quality_score": 1,
                },
            )
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        docs = [_strip_id(doc) async for doc in cursor]
        return list(reversed(docs))
    except (PyMongoError, RuntimeError) as exc:
        logger.error("get_skin_progress failed user=%s: %s", user_id, exc)
        return []


async def save_recommendation(user_id: str, recommendation: dict[str, Any]) -> str | None:
    doc = _sanitise({"user_id": user_id, **recommendation, "created_at": time.time()})
    try:
        result = await get_db()[COLLECTION_RECOMMENDATIONS].insert_one(doc)
        return str(result.inserted_id)
    except (PyMongoError, RuntimeError) as exc:
        logger.error("save_recommendation failed: %s", exc)
        return None


async def get_recommendation_history(user_id: str, limit: int = 10) -> list[dict[str, Any]]:
    try:
        cursor = (
            get_db()[COLLECTION_RECOMMENDATIONS]
            .find({"user_id": user_id})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        return [_strip_id(doc) async for doc in cursor]
    except (PyMongoError, RuntimeError) as exc:
        logger.error("get_recommendation_history failed: %s", exc)
        return []
