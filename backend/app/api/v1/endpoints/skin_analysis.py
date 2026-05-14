"""skin_analysis.py — POST /api/v1/analyze/skin (multipart upload, SkinScanService)."""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from backend.app.api.deps import get_optional_user
from backend.app.api.middleware.scan_upload_limits import enforce_large_upload_abuse, enforce_scan_rate_limit
from backend.app.core.config import settings
from backend.app.services.skin_scan_service import SkinScanService, _upload_validation_message
from backend.app.services.upload_image_validation import sanitize_upload_filename, validate_upload_bytes

logger = logging.getLogger("api.v1.skin_analysis")

router = APIRouter(prefix="/api/v1/analyze", tags=["skin-analysis"])

_ALLOWED_CONTENT_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def _envelope(request_id: str, body: dict[str, Any], *, http_status_label: str) -> dict[str, Any]:
    out = dict(body)
    out["request_id"] = request_id
    out["status"] = http_status_label
    sr = out.get("scan_report")
    if isinstance(sr, dict) and sr.get("disclaimer"):
        out.setdefault("disclaimer", sr["disclaimer"])
    elif out.get("disclaimer"):
        pass
    else:
        out.setdefault("disclaimer", "AI-estimated visual indicators — not a clinical or medical diagnosis.")
    return out


def _map_validation_http(code: str) -> int:
    if code in ("file_too_large", "image_too_large"):
        return status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    return status.HTTP_400_BAD_REQUEST


@router.post(
    "/skin",
    summary="Analyze an uploaded skin photo",
    description=(
        "Multipart upload of a skin image (JPEG, PNG, or WebP). "
        "Runs the full SkinScanService pipeline. Outputs are AI-estimated visual indicators only."
    ),
    responses={
        400: {"description": "Missing or invalid upload"},
        413: {"description": "File exceeds configured maximum size"},
        422: {"description": "Image quality below acceptable thresholds"},
        429: {"description": "Rate limit or abuse protection triggered"},
        500: {"description": "Internal analysis or persistence error"},
    },
)
async def analyze_skin(
    request: Request,
    image: UploadFile | None = File(default=None, description="Skin image (JPEG / PNG / WebP)"),
    metadata: str | None = Form(default=None, description="Optional JSON metadata"),
    scan_id: str | None = Form(default=None, description="Optional client-provided scan id prefix"),
    auth: dict | None = Depends(get_optional_user),
):
    rid = _request_id(request)
    log_extra = {"request_id": rid, "endpoint": "POST /api/v1/analyze/skin"}

    enforce_scan_rate_limit(request)

    if image is None:
        logger.warning("missing_upload_file", extra=log_extra)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing image file (multipart field 'image').",
        )

    ct = (image.content_type or "").lower().strip()
    if ct not in _ALLOWED_CONTENT_TYPES:
        logger.warning("invalid_content_type", extra={**log_extra, "content_type": ct})
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image type '{ct}'. Allowed: {sorted(_ALLOWED_CONTENT_TYPES)}",
        )

    try:
        raw = await image.read()
    except Exception:
        logger.exception("upload_read_failed", extra=log_extra)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not read uploaded file.",
        )

    if not raw:
        logger.warning("empty_upload", extra=log_extra)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image file.")

    max_bytes = settings.SKIN_ANALYSIS_MAX_UPLOAD_BYTES
    if len(raw) > max_bytes:
        logger.warning("payload_too_large", extra={**log_extra, "size_bytes": len(raw), "max_bytes": max_bytes})
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum size of {max_bytes} bytes.",
        )

    enforce_large_upload_abuse(raw, request)

    meta: dict[str, Any] = {}
    if metadata:
        try:
            meta = json.loads(metadata)
            if not isinstance(meta, dict):
                raise ValueError("metadata must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="metadata must be a JSON object string.",
            ) from exc

    user_id: str | None = None
    if auth and auth.get("sub"):
        user_id = str(auth["sub"])
    user_id = user_id or meta.get("user_id") or f"anon_{uuid.uuid4().hex[:12]}"
    if meta.get("user_id"):
        meta = {**meta, "user_id": str(meta["user_id"])}

    client_scan = scan_id or meta.get("scan_id")
    if client_scan is not None:
        client_scan = str(client_scan).strip() or None

    safe_name = sanitize_upload_filename(image.filename)

    try:
        validate_upload_bytes(
            raw,
            declared_content_type=ct,
            original_filename=safe_name or "upload",
            max_bytes=max_bytes,
            max_pixels=settings.SKIN_ANALYSIS_MAX_IMAGE_PIXELS,
        )
    except ValueError as exc:
        code = str(exc)
        logger.warning("upload_validation_failed", extra={**log_extra, "error_code": code})
        raise HTTPException(status_code=_map_validation_http(code), detail=_upload_validation_message(code))

    logger.info("skin_analyze_start", extra={**log_extra, "user_id": user_id, "bytes": len(raw)})

    try:
        result = await SkinScanService.process_skin_bytes(
            raw,
            user_id=user_id,
            request_id=client_scan or rid,
            original_filename=safe_name,
            persist_report=True,
            upload_assets=True,
            upload_security_validated=True,
        )
    except Exception:
        logger.exception("skin_analyze_pipeline_error", extra=log_extra)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Skin analysis pipeline failed.",
        )

    if not result.get("success"):
        if result.get("rejection_type") == "image_quality":
            payload = _envelope(rid, result, http_status_label="quality_rejected")
            return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload)
        err = str(result.get("error_code") or "")
        if err in (
            "decode_failed",
            "empty_file",
            "not_an_image",
            "content_type_mismatch",
            "extension_mismatch",
            "file_too_large",
            "image_too_large",
        ):
            raise HTTPException(
                status_code=_map_validation_http(err),
                detail=result.get("message") or _upload_validation_message(err),
            )
        logger.error("skin_analyze_failed", extra={**log_extra, "error_code": err})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("message") or "Skin analysis failed.",
        )

    payload = _envelope(rid, {**result, "metadata": meta}, http_status_label="success")
    logger.info("skin_analyze_complete", extra={**log_extra, "user_id": user_id, "scan_id": result.get("scan_id")})
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)
