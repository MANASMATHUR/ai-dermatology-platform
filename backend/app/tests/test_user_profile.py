"""test_user_profile.py — Tests for user, profile, skin profile, health history, allergies, medications, lifestyle routes."""
from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, patch


def _auth_headers(app):
    """Generate a valid JWT for test user."""
    from backend.app.core.security import create_access_token
    token = create_access_token("test-uid", {"role": "user"})
    return {"Authorization": f"Bearer {token}"}


# ── /users/me ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_me():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_user = {"id": "test-uid", "email": "u@example.com", "full_name": "U", "role": "user", "created_at": None}
    with patch("backend.app.services.users.user_service.get_user", new=AsyncMock(return_value=mock_user)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me", headers=_auth_headers(app))
    assert resp.status_code == 200
    assert resp.json()["id"] == "test-uid"


@pytest.mark.asyncio
async def test_get_me_unauthenticated():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/users/me")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_update_me():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_user = {"id": "test-uid", "email": "u@example.com", "full_name": "Updated", "role": "user", "created_at": None}
    with patch("backend.app.services.users.user_service.update_user", new=AsyncMock(return_value=mock_user)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.patch("/api/v1/users/me", json={"full_name": "Updated"}, headers=_auth_headers(app))
    assert resp.status_code == 200
    assert resp.json()["full_name"] == "Updated"


# ── /users/me/profile ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_profile():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_profile = {"user_id": "test-uid", "full_name": "U", "phone": None, "date_of_birth": None, "gender": None, "location": None, "avatar_url": None}
    with patch("backend.app.services.users.profile_service.get_profile", new=AsyncMock(return_value=mock_profile)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/profile", headers=_auth_headers(app))
    assert resp.status_code == 200
    assert resp.json()["user_id"] == "test-uid"


@pytest.mark.asyncio
async def test_upsert_profile():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock_profile = {"user_id": "test-uid", "full_name": "New Name", "phone": None, "date_of_birth": None, "gender": "female", "location": None, "avatar_url": None}
    with patch("backend.app.services.users.profile_service.upsert_profile", new=AsyncMock(return_value=mock_profile)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put("/api/v1/users/me/profile", json={"full_name": "New Name", "gender": "female"}, headers=_auth_headers(app))
    assert resp.status_code == 200


# ── /users/me/skin-profile ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_skin_profile():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "skin_type": "oily"}
    with patch("backend.app.services.users.skin_profile_service.get_skin_profile", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/skin-profile", headers=_auth_headers(app))
    assert resp.status_code == 200
    assert resp.json()["user_id"] == "test-uid"


@pytest.mark.asyncio
async def test_upsert_skin_profile():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "skin_type": "dry"}
    with patch("backend.app.services.users.skin_profile_service.upsert_skin_profile", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put("/api/v1/users/me/skin-profile", json={"skin_type": "dry"}, headers=_auth_headers(app))
    assert resp.status_code == 200


# ── /users/me/health-history ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_health_history():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "hormonal_conditions": []}
    with patch("backend.app.services.users.health_history_service.get_health_history", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/health-history", headers=_auth_headers(app))
    assert resp.status_code == 200


# ── /users/me/allergies ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_list_allergies():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = [{"id": "a1", "user_id": "test-uid", "name": "Pollen", "severity": "mild", "notes": ""}]
    with patch("backend.app.services.users.allergy_service.list_allergies", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/allergies", headers=_auth_headers(app))
    assert resp.status_code == 200
    assert len(resp.json()) == 1


@pytest.mark.asyncio
async def test_add_allergy():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"id": "a2", "user_id": "test-uid", "name": "Dust", "severity": "moderate", "notes": ""}
    with patch("backend.app.services.users.allergy_service.add_allergy", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/users/me/allergies", json={"name": "Dust", "severity": "moderate"}, headers=_auth_headers(app))
    assert resp.status_code == 201


# ── /users/me/medications ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_list_medications():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = [{"id": "m1", "user_id": "test-uid", "name": "Retinol", "dosage": "0.1%", "frequency": "nightly", "notes": ""}]
    with patch("backend.app.services.users.medication_service.list_medications", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/medications", headers=_auth_headers(app))
    assert resp.status_code == 200
    assert len(resp.json()) == 1


@pytest.mark.asyncio
async def test_add_medication():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"id": "m2", "user_id": "test-uid", "name": "Niacinamide", "dosage": "10%", "frequency": "daily", "notes": ""}
    with patch("backend.app.services.users.medication_service.add_medication", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/users/me/medications", json={"name": "Niacinamide", "dosage": "10%", "frequency": "daily"}, headers=_auth_headers(app))
    assert resp.status_code == 201


# ── /users/me/lifestyle ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_lifestyle():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "sleep_hours": 7.5}
    with patch("backend.app.services.users.lifestyle_service.get_lifestyle", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/lifestyle", headers=_auth_headers(app))
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_upsert_lifestyle():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "sleep_hours": 8.0}
    with patch("backend.app.services.users.lifestyle_service.upsert_lifestyle", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put("/api/v1/users/me/lifestyle", json={"sleep_hours": 8.0}, headers=_auth_headers(app))
    assert resp.status_code == 200


# ── /users/me/budget-preferences ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_budget():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "monthly_budget_inr": 2000.0}
    with patch("backend.app.services.users.budget_preference_service.get_budget", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/users/me/budget-preferences", headers=_auth_headers(app))
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_upsert_budget():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app

    mock = {"user_id": "test-uid", "monthly_budget_inr": 3000.0}
    with patch("backend.app.services.users.budget_preference_service.upsert_budget", new=AsyncMock(return_value=mock)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put("/api/v1/users/me/budget-preferences", json={"monthly_budget_inr": 3000.0}, headers=_auth_headers(app))
    assert resp.status_code == 200
