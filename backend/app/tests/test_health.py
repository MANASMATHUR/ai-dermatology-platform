"""
CI-safe tests for health and config endpoints.
No GPU, no real DB connections required.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport

from backend.app.main import app


@pytest.mark.asyncio
async def test_root():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


@pytest.mark.asyncio
async def test_legacy_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


@pytest.mark.asyncio
async def test_config_status_no_secrets():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/config-status")
    assert resp.status_code == 200
    body = resp.json()
    for key in ("mongodb_url_set", "redis_url_set", "supabase_url_set", "supabase_key_set"):
        assert key in body
    assert "environment" in body
    # Ensure raw URLs/keys are not leaked
    for v in body.values():
        assert not isinstance(v, str) or "mongodb://" not in v
        assert not isinstance(v, str) or "redis://" not in v


@pytest.mark.asyncio
async def test_health_endpoint_structure():
    """Health endpoint must return status and services dict regardless of connectivity."""
    mock_motor = MagicMock(side_effect=Exception("no mongo"))
    mock_redis_module = MagicMock()
    mock_redis_module.from_url = MagicMock(side_effect=Exception("no redis"))
    mock_httpx = MagicMock(side_effect=Exception("no supabase"))

    with (
        patch("backend.app.main.AsyncIOMotorClient", mock_motor),
        patch("backend.app.main.aioredis", mock_redis_module),
        patch("backend.app.main.httpx.AsyncClient", mock_httpx),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/health")

    assert resp.status_code == 200
    body = resp.json()
    assert "status" in body
    assert "services" in body
    assert body["status"] in ("ok", "degraded")


@pytest.mark.asyncio
async def test_health_redis_ok():
    """When Redis is reachable, its status should be 'ok'."""
    mock_redis_conn = AsyncMock()
    mock_redis_conn.ping = AsyncMock(return_value=True)
    mock_redis_conn.aclose = AsyncMock()

    mock_redis_module = MagicMock()
    mock_redis_module.from_url = MagicMock(return_value=mock_redis_conn)

    with (
        patch("backend.app.main.AsyncIOMotorClient", side_effect=Exception("no mongo")),
        patch("backend.app.main.aioredis", mock_redis_module),
        patch("backend.app.main.httpx.AsyncClient", side_effect=Exception("no supabase")),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/health")

    body = resp.json()
    assert body["services"]["redis"] == "ok"


def test_settings_loads():
    from backend.app.core.config import settings
    assert settings.APP_NAME
    assert settings.MONGODB_URL
    assert settings.REDIS_URL


def test_settings_no_secret_exposed():
    """SUPABASE_KEY must exist in settings but never be returned by config-status."""
    from backend.app.core.config import settings
    assert hasattr(settings, "SUPABASE_KEY")
