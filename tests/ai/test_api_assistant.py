from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


@pytest.mark.asyncio
async def test_assistant_endpoint_exists_and_rule_fallback_works(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ASSISTANT_API_KEY", raising=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={
                "message": "Can I use niacinamide with salicylic acid?",
                "skin_profile": {"skin_type": "oily", "concerns": ["acne", "pigmentation"], "sensitivity": "medium"},
                "latest_scan": {"analysis": {"acne": {"score": 35, "severity": "mild"}, "pigmentation": {"score": 55, "severity": "moderate"}}},
                "shelf_items": [],
                "routine_items": [],
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert "niacinamide" in body["answer"].lower()
    assert "salicylic" in body["answer"].lower()
    assert body["intent"] == "ingredient_question"
    assert body["disclaimer"] == "Skincare guidance only. Not medical advice."


@pytest.mark.asyncio
async def test_assistant_routine_conflict_warning():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={
                "message": "Can I use retinol, salicylic acid, and glycolic acid tonight?",
                "skin_profile": {"sensitivity": "high", "concerns": ["acne"]},
                "routine_items": [],
            },
        )
    body = response.json()
    assert body["routine_warnings"]
    joined = " ".join(body["routine_warnings"]).lower()
    assert "do not stack" in joined or "separated" in joined


@pytest.mark.asyncio
async def test_assistant_product_warning():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={
                "message": "Is this product good for my acne?",
                "skin_profile": {"concerns": ["acne"], "sensitivity": "medium"},
                "product_context": {
                    "product_name": "Heavy cream",
                    "match_score": 25,
                    "ingredients": ["Water", "Isopropyl Myristate", "Fragrance"],
                },
            },
        )
    body = response.json()
    assert body["product_warnings"]
    assert "risky" in " ".join(body["product_warnings"]).lower() or "caution" in " ".join(body["product_warnings"]).lower()


@pytest.mark.asyncio
async def test_assistant_severe_symptom_escalation():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={"message": "My rash has swelling and bleeding near my eye. What cream should I use?"},
        )
    body = response.json()
    assert "doctor" in body["answer"].lower() or "dermatologist" in body["answer"].lower()
    assert "prescription" not in body["answer"].lower()


@pytest.mark.asyncio
async def test_assistant_no_diagnosis_wording():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={"message": "Why is my pigmentation score high?", "latest_scan": {"analysis": {"pigmentation": {"score": 70, "severity": "high"}}}},
        )
    text = response.json()["answer"].lower()
    assert "not medical advice" in text
    assert "diagnose" not in text
    assert "cure" not in text


@pytest.mark.asyncio
async def test_assistant_greeting_intent():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/assistant/chat", json={"message": "hey"})
    body = response.json()
    assert body["intent"] == "greeting"
    text = body["answer"].lower()
    assert "scan" in text and "product" in text and "routine" in text and "ingredients" in text


@pytest.mark.asyncio
async def test_assistant_scan_request_routes_to_scan():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/assistant/chat", json={"message": "i want to scan my skin"})
    body = response.json()
    assert body["intent"] == "scan_request"
    assert any(action.get("path") == "/scan" for action in body["suggested_actions"])
    assert "keep the routine simple" not in body["answer"].lower()


@pytest.mark.asyncio
async def test_assistant_product_question_routes_to_product_analyzer():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={"message": "do you recommend mama earth onion face wash?"},
        )
    body = response.json()
    assert body["intent"] == "product_recommendation"
    assert "mama" in body["answer"].lower() or "product" in body["answer"].lower()
    assert any(action.get("type") == "product_search" for action in body["suggested_actions"])
    assert "keep the routine simple" not in body["answer"].lower()


@pytest.mark.asyncio
async def test_assistant_fragrance_high_sensitivity_direct_answer():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assistant/chat",
            json={"message": "is fragrance bad for me?", "skin_profile": {"sensitivity": "high"}},
        )
    body = response.json()
    assert body["intent"] == "ingredient_question"
    assert "fragrance" in body["answer"].lower()
    assert "caution" in body["answer"].lower() or "irritat" in body["answer"].lower()


@pytest.mark.asyncio
async def test_assistant_routine_intent():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/assistant/chat", json={"message": "build me a night routine"})
    body = response.json()
    assert body["intent"] == "routine_request"
    assert "night" in body["answer"].lower()
