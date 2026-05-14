"""skin_analysis.py — Deprecated: use ``backend.app.api.v1.endpoints.skin_analysis``.

This module is no longer registered on the FastAPI app; kept for reference only.
"""
from __future__ import annotations
import json
import logging
import uuid
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from backend.app.api.middleware.auth_middleware import optional_auth
from backend.app.api.schemas.analysis_schema import SkinAnalysisResponse, AnalysisErrorResponse
from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig

logger = logging.getLogger("api.skin_analysis")
router = APIRouter(prefix="/api/v1/analyze", tags=["skin-analysis"])

# Max upload size: 10 MB
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Shared pipeline instance (module-level singleton)
_pipeline: SkinAnalysisPipeline | None = None


def _get_pipeline() -> SkinAnalysisPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=True))
    return _pipeline


def _decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — unsupported format or corrupt file.")
    return img


@router.post(
    "/skin",
    response_model=SkinAnalysisResponse,
    responses={
        400: {"model": AnalysisErrorResponse},
        413: {"model": AnalysisErrorResponse},
        422: {"model": AnalysisErrorResponse},
        500: {"model": AnalysisErrorResponse},
    },
    summary="Analyse a skin image",
    description=(
        "Upload a facial image (JPEG/PNG/WebP, max 10 MB). "
        "Returns AI-estimated visual skin analysis. Not a medical diagnosis."
    ),
)
async def analyze_skin(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(..., description="Facial image (JPEG/PNG/WebP, max 10 MB)"),
    metadata: str | None = Form(default=None, description="Optional JSON metadata string"),
    historical_refs: str | None = Form(default=None, description="Optional JSON array of prior scan summaries"),
    auth: dict | None = Depends(optional_auth),
):
    request_id = str(uuid.uuid4())[:12]

    # ── Validate content type ─────────────────────────────────────────────────
    ct = (image.content_type or "").lower()
    if ct not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image type '{ct}'. Accepted: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    # ── Read and size-check ───────────────────────────────────────────────────
    raw = await image.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds 10 MB limit ({len(raw) // 1024} KB received).",
        )
    if len(raw) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image file.")

    # ── Decode image ──────────────────────────────────────────────────────────
    try:
        img = _decode_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    # ── Parse optional fields ─────────────────────────────────────────────────
    meta: dict[str, Any] = {}
    if metadata:
        try:
            meta = json.loads(metadata)
        except json.JSONDecodeError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="metadata must be valid JSON.")

    history: list[dict[str, Any]] = []
    if historical_refs:
        try:
            history = json.loads(historical_refs)
            if not isinstance(history, list):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="historical_refs must be a JSON array.")

    if auth:
        meta.setdefault("user_id", auth.get("sub"))

    # ── Run pipeline (async, non-blocking) ────────────────────────────────────
    pipeline = _get_pipeline()
    try:
        report = await pipeline.analyze_async(img, request_id=request_id, metadata=meta, historical_scans=history)
    except Exception as exc:
        logger.exception("[%s] Pipeline error", request_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Analysis failed: {exc}")

    if report.get("status") == "rejected":
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={**report, "request_id": request_id},
        )

    logger.info("[%s] Analysis complete %.1fms", request_id, report.get("total_processing_ms", 0))
    return JSONResponse(content=report)
