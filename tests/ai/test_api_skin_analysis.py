from __future__ import annotations

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app


def _jpeg() -> bytes:
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    img[35:85, 35:85] = 160
    _, b = cv2.imencode(".jpg", img)
    return b.tobytes()


@pytest.mark.asyncio
async def test_analyze_skin_endpoint_returns_json():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/v1/analyze/skin", files={"image": ("f.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code in (200, 422)
    body = r.json()
    assert "request_id" in body
    assert "disclaimer" in body
