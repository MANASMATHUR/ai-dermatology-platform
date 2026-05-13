"""analysis.py — POST /api/v1/analysis/face — face analysis pipeline endpoint."""
from __future__ import annotations
import base64
import logging
import uuid
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("api.analysis")
router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])


class FaceAnalysisRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG face image")
    user_id: str | None = None
    session_id: str | None = None


def _decode(b64: str) -> np.ndarray:
    try:
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("imdecode returned None")
        return img
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image: {exc}") from exc


@router.post("/face", summary="Run full face skin analysis pipeline")
async def analyze_face(payload: FaceAnalysisRequest) -> dict[str, Any]:
    """
    Run the full face skin analysis pipeline on a base64-encoded image.

    Returns AI-estimated visual indicators. **Not a medical diagnosis.**
    """
    image_bgr = _decode(payload.image_base64)
    request_id = str(uuid.uuid4())[:12]

    from backend.app.services.detection.face_analyzer.face_analysis_pipeline import (
        run_face_analysis_pipeline,
    )

    report = run_face_analysis_pipeline(
        image_bgr,
        request_id=request_id,
        user_metadata={"user_id": payload.user_id, "session_id": payload.session_id},
    )

    if report.get("status") == "rejected":
        raise HTTPException(status_code=422, detail=report.get("reason", "analysis_rejected"))

    return report
