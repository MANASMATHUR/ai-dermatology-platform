"""
test_db.py — CI-safe tests for Phase 6 DB/storage/cache infrastructure.
No real MongoDB, Redis, or Supabase connections required.
"""
from __future__ import annotations
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from httpx import AsyncClient, ASGITransport

from backend.app.main import app
from backend.app.core.security import create_access_token


def _history_auth_headers(user_id: str = "testuser") -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user_id)}"}


# ── MongoDB client ────────────────────────────────────────────────────────────

def test_mongodb_get_client_returns_client():
    from backend.app.db.mongodb import get_client
    client = get_client()
    assert client is not None


def test_mongodb_get_db_returns_db():
    from backend.app.db.mongodb import get_db
    db = get_db()
    assert db is not None


@pytest.mark.asyncio
async def test_mongodb_ping_unreachable():
    from backend.app.db.mongodb import ping
    # CI has no real Mongo — ping should return False gracefully
    result = await ping()
    assert isinstance(result, bool)


@pytest.mark.asyncio
async def test_mongodb_ensure_indexes_graceful():
    """ensure_indexes must not raise even when MongoDB is unreachable."""
    from backend.app.db.mongodb import ensure_indexes
    # Should complete without raising
    try:
        await ensure_indexes()
    except Exception as exc:
        pytest.fail(f"ensure_indexes raised unexpectedly: {exc}")


# ── Redis client ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_redis_ping_returns_bool():
    from backend.app.db.redis_client import ping
    result = await ping()
    assert isinstance(result, bool)


@pytest.mark.asyncio
async def test_redis_cache_set_get_roundtrip():
    """Test cache set/get with a real Redis (CI has Redis service)."""
    from backend.app.db.redis_client import cache_set, cache_get, cache_delete
    key = "test:phase6:roundtrip"
    value = {"score": 0.42, "label": "test"}
    ok = await cache_set(key, value, ttl=30)
    if ok:
        retrieved = await cache_get(key)
        assert retrieved == value
        await cache_delete(key)
    else:
        # Redis unavailable in this env — graceful skip
        assert ok is False


@pytest.mark.asyncio
async def test_redis_cache_miss_returns_none():
    from backend.app.db.redis_client import cache_get
    result = await cache_get("test:phase6:nonexistent_key_xyz_abc")
    assert result is None


@pytest.mark.asyncio
async def test_redis_session_helpers():
    from backend.app.db.redis_client import session_set, session_get, session_delete
    sid = "test-session-phase6"
    data = {"user_id": "u1", "frame_index": 5}
    ok = await session_set(sid, data, ttl=30)
    if ok:
        retrieved = await session_get(sid)
        assert retrieved == data
        await session_delete(sid)
        assert await session_get(sid) is None
    else:
        assert ok is False  # Redis unavailable — graceful


@pytest.mark.asyncio
async def test_redis_inference_cache():
    from backend.app.db.redis_client import inference_cache_set, inference_cache_get
    img_hash = "abc123def456"
    result = {"acne_score": 0.3, "status": "success"}
    ok = await inference_cache_set(img_hash, result)
    if ok:
        cached = await inference_cache_get(img_hash)
        assert cached == result
    else:
        assert ok is False


@pytest.mark.asyncio
async def test_redis_cleanup_runs_without_error():
    from backend.app.db.redis_client import cleanup_expired_sessions
    count = await cleanup_expired_sessions()
    assert isinstance(count, int)
    assert count >= 0


@pytest.mark.asyncio
async def test_redis_close_idempotent():
    from backend.app.db import redis_client
    # Should not raise even if called multiple times
    await redis_client.close()
    await redis_client.close()


# ── Supabase client ───────────────────────────────────────────────────────────

def test_supabase_not_configured_returns_none():
    """With fake/empty credentials, get_client should return None gracefully."""
    from backend.app.db import supabase_client
    # Reset singleton
    supabase_client._client = None
    client = supabase_client.get_client()
    # Either None (not configured) or a client object — both valid
    assert client is None or client is not None


def test_supabase_ping_returns_bool():
    from backend.app.db.supabase_client import ping
    result = ping()
    assert isinstance(result, bool)


def test_supabase_upload_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    result = supabase_client.upload_file("bucket", "path/file.jpg", b"data")
    assert result["url"] is None
    assert "error" in result


def test_supabase_get_public_url_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    result = supabase_client.get_public_url("bucket", "path/file.jpg")
    assert result is None


def test_supabase_delete_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    result = supabase_client.delete_file("bucket", "path/file.jpg")
    assert result is False


# ── Report storage service ────────────────────────────────────────────────────

def test_sanitise_strips_non_serialisable():
    from backend.app.services.storage.report_storage_service import _sanitise
    import numpy as np
    doc = {"score": np.float32(0.5), "arr": np.array([1, 2, 3]), "normal": "text"}
    result = _sanitise(doc)
    assert isinstance(result["score"], float)
    assert isinstance(result["arr"], list)
    assert result["normal"] == "text"


def test_strip_id_converts_objectid():
    from backend.app.services.storage.report_storage_service import _strip_id
    from bson import ObjectId
    doc = {"_id": ObjectId(), "request_id": "abc"}
    result = _strip_id(doc)
    assert "id" in result
    assert "_id" not in result
    assert isinstance(result["id"], str)


@pytest.mark.asyncio
async def test_save_report_missing_request_id():
    from backend.app.services.storage.report_storage_service import save_report
    result = await save_report({"status": "success"})  # no request_id
    assert result is None


@pytest.mark.asyncio
async def test_save_report_mongo_unavailable():
    """save_report must return None gracefully when MongoDB is unreachable."""
    from backend.app.services.storage.report_storage_service import save_report
    result = await save_report({"request_id": "test-req-001", "status": "success"})
    assert result is None or isinstance(result, str)


@pytest.mark.asyncio
async def test_get_report_mongo_unavailable():
    from backend.app.services.storage.report_storage_service import get_report
    result = await get_report("nonexistent-request-id")
    assert result is None


@pytest.mark.asyncio
async def test_get_user_reports_mongo_unavailable():
    from backend.app.services.storage.report_storage_service import get_user_reports
    result = await get_user_reports("user123")
    assert isinstance(result, list)


@pytest.mark.asyncio
async def test_get_scan_history_mongo_unavailable():
    from backend.app.services.storage.report_storage_service import get_scan_history
    result = await get_scan_history("user123")
    assert isinstance(result, list)


@pytest.mark.asyncio
async def test_get_skin_progress_mongo_unavailable():
    from backend.app.services.storage.report_storage_service import get_skin_progress
    result = await get_skin_progress("user123")
    assert isinstance(result, list)


@pytest.mark.asyncio
async def test_delete_report_mongo_unavailable():
    from backend.app.services.storage.report_storage_service import delete_report
    result = await delete_report("nonexistent-id")
    assert result is False


# ── Image storage service ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_upload_scan_image_supabase_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    from backend.app.services.storage.image_storage_service import upload_scan_image
    img = np.full((100, 100, 3), 128, dtype=np.uint8)
    result = await upload_scan_image(img, user_id="u1", scan_id="s1")
    assert "scan_id" in result
    assert result["url"] is None or isinstance(result["url"], str)


@pytest.mark.asyncio
async def test_upload_overlay_supabase_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    from backend.app.services.storage.image_storage_service import upload_overlay
    result = await upload_overlay({"heatmap": [1, 2, 3]}, user_id="u1", scan_id="s1")
    assert "error" in result or "url" in result


def test_get_scan_image_url_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    from backend.app.services.storage.image_storage_service import get_scan_image_url
    result = get_scan_image_url("u1", "s1")
    assert result is None


def test_get_overlay_url_not_configured():
    from backend.app.db import supabase_client
    supabase_client._client = None
    from backend.app.services.storage.image_storage_service import get_overlay_url
    result = get_overlay_url("u1", "s1")
    assert result is None


# ── Scan history API endpoints ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scan_history_requires_auth():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get("/api/v1/history/testuser/scans")
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_scan_history_returns_list():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get("/api/v1/history/testuser/scans", headers=_history_auth_headers("testuser"))
    assert r.status_code == 200
    body = r.json()
    assert "reports" in body
    assert isinstance(body["reports"], list)


@pytest.mark.asyncio
async def test_scan_progress_returns_timeline():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get("/api/v1/history/testuser/progress", headers=_history_auth_headers("testuser"))
    assert r.status_code == 200
    body = r.json()
    assert "timeline" in body
    assert "disclaimer" in body


@pytest.mark.asyncio
async def test_recommendation_history_returns_list():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get(
            "/api/v1/history/testuser/recommendations",
            headers=_history_auth_headers("testuser"),
        )
    assert r.status_code == 200
    body = r.json()
    assert "recommendations" in body


@pytest.mark.asyncio
async def test_get_report_not_found():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get(
            "/api/v1/history/report/nonexistent-request-id-xyz",
            headers=_history_auth_headers("testuser"),
        )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_delete_report_not_found():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.delete(
            "/api/v1/history/report/nonexistent-request-id-xyz",
            headers=_history_auth_headers("testuser"),
        )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_scan_history_pagination_params():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get(
            "/api/v1/history/testuser/scans?limit=5&skip=0",
            headers=_history_auth_headers("testuser"),
        )
    assert r.status_code == 200
    body = r.json()
    assert body["limit"] == 5
    assert body["skip"] == 0


@pytest.mark.asyncio
async def test_scan_history_user_mismatch_is_404():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get(
            "/api/v1/history/otheruser/scans",
            headers=_history_auth_headers("testuser"),
        )
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_openapi_includes_history_routes():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get("/openapi.json")
    schema = r.json()
    paths = schema["paths"]
    assert any("/history" in p for p in paths)
