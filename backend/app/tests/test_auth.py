"""test_auth.py — Tests for auth endpoints (register, login, refresh)."""
from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_register_success():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_user = {"id": "uid-1", "email": "test@example.com", "full_name": "Test", "role": "user"}
    with patch("backend.app.services.auth.auth_service.register", new=AsyncMock(return_value=mock_user)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/register", json={
                "email": "test@example.com",
                "password": "password123",
                "full_name": "Test",
            })
    assert resp.status_code == 201
    assert resp.json()["success"] is True


@pytest.mark.asyncio
async def test_register_duplicate():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    with patch("backend.app.services.auth.auth_service.register", new=AsyncMock(return_value=None)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/register", json={
                "email": "dup@example.com",
                "password": "password123",
            })
    assert resp.status_code == 409


@pytest.mark.asyncio
async def test_register_weak_password():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/register", json={
            "email": "test@example.com",
            "password": "short",
        })
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_login_success():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_tokens = {"access_token": "acc", "refresh_token": "ref", "token_type": "bearer"}
    with patch("backend.app.services.auth.auth_service.login", new=AsyncMock(return_value=mock_tokens)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/login", json={
                "email": "test@example.com",
                "password": "password123",
            })
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_login_invalid_credentials():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    with patch("backend.app.services.auth.auth_service.login", new=AsyncMock(return_value=None)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/login", json={
                "email": "wrong@example.com",
                "password": "wrongpass",
            })
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_refresh_success():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_tokens = {"access_token": "new_acc", "refresh_token": "new_ref", "token_type": "bearer"}
    with patch("backend.app.services.auth.auth_service.refresh", new=AsyncMock(return_value=mock_tokens)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/refresh", json={"refresh_token": "some_token"})
    assert resp.status_code == 200
    assert "access_token" in resp.json()


@pytest.mark.asyncio
async def test_refresh_invalid():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    with patch("backend.app.services.auth.auth_service.refresh", new=AsyncMock(return_value=None)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/refresh", json={"refresh_token": "bad_token"})
    assert resp.status_code == 401


def test_password_hashing():
    from backend.app.core.security import hash_password, verify_password
    hashed = hash_password("mysecretpassword")
    assert hashed != "mysecretpassword"
    assert verify_password("mysecretpassword", hashed)
    assert not verify_password("wrongpassword", hashed)


def test_jwt_create_and_decode():
    from backend.app.core.security import create_access_token, decode_token
    token = create_access_token("user-123", {"role": "user"})
    payload = decode_token(token)
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"
    assert payload["role"] == "user"


def test_refresh_token_type():
    from backend.app.core.security import create_refresh_token, decode_token
    token = create_refresh_token("user-456")
    payload = decode_token(token)
    assert payload["sub"] == "user-456"
    assert payload["type"] == "refresh"
