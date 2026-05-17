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
from backend.app.ai.pipelines.live_skin_scan_pipeline import analyze_live_skin_scan
from backend.app.core.config import settings
from backend.app.services.skin_scan_service import SkinScanService, _upload_validation_message
from backend.app.services.upload_image_validation import (
    decode_upload_image_bgr,
    declared_type_is_allowed,
    sanitize_upload_filename,
    upload_extension_allowed,
    validate_upload_bytes,
)

logger = logging.getLogger("api.v1.skin_analysis")

router = APIRouter(prefix="/api/v1/analyze", tags=["skin-analysis"])

_ALLOWED_CONTENT_TYPES = frozenset(
    {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp"}
)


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


def _rejection_payload(
    request_id: str,
    rejection_type: str,
    message: str,
    *,
    reason_codes: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _envelope(
        request_id,
        {
            "success": False,
            "rejection_type": rejection_type,
            "message": message,
            "reason_codes": reason_codes or [rejection_type],
            "details": details or {},
        },
        http_status_label="quality_rejected",
    )


def _validation_response(
    request_id: str,
    code: str,
    *,
    http_status: int | None = None,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    response_code = http_status or _map_validation_http(code)
    message = _upload_validation_message(code)
    if code == "image_decode_failed":
        message = "Could not read this image. Try a standard JPG, PNG, or WebP."
    payload = _rejection_payload(request_id, code, message, reason_codes=[code], details=details)
    return JSONResponse(status_code=response_code, content=payload)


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
        return _validation_response(
            rid,
            "missing_image",
            http_status=status.HTTP_400_BAD_REQUEST,
            details={"field": "image"},
        )

    ct = (image.content_type or "").lower().strip()
    filename = image.filename or ""
    if (ct and not declared_type_is_allowed(ct)) or not upload_extension_allowed(filename):
        logger.warning("invalid_content_type", extra={**log_extra, "content_type": ct})
        return _validation_response(
            rid,
            "unsupported_file_type",
            http_status=status.HTTP_400_BAD_REQUEST,
            details={"content_type": ct, "allowed_content_types": sorted(_ALLOWED_CONTENT_TYPES)},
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
        return _validation_response(rid, "empty_file", http_status=status.HTTP_400_BAD_REQUEST)

    max_bytes = settings.SKIN_ANALYSIS_MAX_UPLOAD_BYTES
    if len(raw) > max_bytes:
        logger.warning("payload_too_large", extra={**log_extra, "size_bytes": len(raw), "max_bytes": max_bytes})
        return _validation_response(
            rid,
            "file_too_large",
            http_status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            details={"max_bytes": max_bytes},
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
            original_filename=image.filename,
            max_bytes=max_bytes,
            max_pixels=settings.SKIN_ANALYSIS_MAX_IMAGE_PIXELS,
        )
    except ValueError as exc:
        code = str(exc)
        logger.warning("upload_validation_failed", extra={**log_extra, "error_code": code})
        return _validation_response(rid, code)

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
            "image_decode_failed",
            "empty_file",
            "not_an_image",
            "unsupported_file_type",
            "content_type_mismatch",
            "extension_mismatch",
            "file_too_large",
            "image_too_large",
        ):
            return _validation_response(rid, err)
        logger.error("skin_analyze_failed", extra={**log_extra, "error_code": err})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("message") or "Skin analysis failed.",
        )

    payload = _envelope(rid, {**result, "metadata": meta}, http_status_label="success")
    logger.info("skin_analyze_complete", extra={**log_extra, "user_id": user_id, "scan_id": result.get("scan_id")})
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)


@router.post(
    "/skin/live-scan",
    summary="Analyze selected live-camera skin scan frames",
    description=(
        "Multipart upload of selected guided live-camera frames. "
        "This is a multi-angle live scan, not a depth-based medical 3D scan."
    ),
)
async def analyze_skin_live_scan(
    request: Request,
    frames: list[UploadFile] = File(..., description="Selected scan frames"),
    steps: str = Form(..., description="JSON array matching frame order"),
    metadata: str | None = Form(default=None, description="Optional JSON metadata"),
    auth: dict | None = Depends(get_optional_user),
):
    rid = _request_id(request)
    log_extra = {"request_id": rid, "endpoint": "POST /api/v1/analyze/skin/live-scan"}

    enforce_scan_rate_limit(request)

    if not frames:
        return _validation_response(rid, "insufficient_frames", http_status=status.HTTP_400_BAD_REQUEST)
    if len(frames) < 3:
        payload = _rejection_payload(
            rid,
            "image_quality",
            "At least front, left, and right frames are required.",
            reason_codes=["insufficient_frames"],
        )
        payload["scan_type"] = "live_multi_angle"
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload)
    if len(frames) > 8:
        payload = _rejection_payload(
            rid,
            "image_quality",
            "Live scan accepts up to 8 selected frames.",
            reason_codes=["too_many_frames"],
        )
        payload["scan_type"] = "live_multi_angle"
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=payload)

    try:
        parsed_steps = json.loads(steps)
        if not isinstance(parsed_steps, list) or not all(isinstance(step, str) for step in parsed_steps):
            raise ValueError("steps must be a JSON string array")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="steps must be a JSON array of strings.") from exc
    parsed_steps = [step.strip() for step in parsed_steps if step.strip()]
    if len(parsed_steps) != len(frames):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="steps length must match frames length.")

    required = {"front", "left", "right"}
    if not required.issubset(set(parsed_steps)):
        payload = _rejection_payload(
            rid,
            "image_quality",
            "The live scan needs front, slight-left, and slight-right frames.",
            reason_codes=["insufficient_angles"],
        )
        payload["scan_type"] = "live_multi_angle"
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload)

    meta: dict[str, Any] = {}
    if metadata:
        try:
            meta = json.loads(metadata)
            if not isinstance(meta, dict):
                raise ValueError("metadata must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="metadata must be a JSON object string.") from exc
    if auth and auth.get("sub"):
        meta.setdefault("user_id", str(auth["sub"]))
    meta.setdefault("request_id", rid)

    max_bytes = settings.SKIN_ANALYSIS_MAX_UPLOAD_BYTES
    decoded_frames = []
    for index, frame in enumerate(frames):
        ct = (frame.content_type or "").lower().strip()
        if (ct and not declared_type_is_allowed(ct)) or not upload_extension_allowed(frame.filename):
            logger.warning("live_scan_unsupported_file_type", extra={**log_extra, "index": index, "content_type": ct})
            payload = _rejection_payload(
                rid,
                "unsupported_file_type",
                "Please upload JPG, PNG, or WebP frames.",
                reason_codes=["unsupported_file_type"],
                details={"frame_index": index, "content_type": ct},
            )
            payload["scan_type"] = "live_multi_angle"
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=payload)

        try:
            raw = await frame.read()
        except Exception:
            logger.exception("live_scan_frame_read_failed", extra={**log_extra, "index": index})
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not read uploaded frame.")
        if len(raw) > max_bytes:
            payload = _rejection_payload(
                rid,
                "file_too_large",
                "One of the selected frames exceeds the maximum upload size.",
                reason_codes=["file_too_large"],
                details={"frame_index": index, "max_bytes": max_bytes},
            )
            payload["scan_type"] = "live_multi_angle"
            return JSONResponse(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, content=payload)
        enforce_large_upload_abuse(raw, request)
        try:
            validate_upload_bytes(
                raw,
                declared_content_type=ct,
                original_filename=frame.filename,
                max_bytes=max_bytes,
                max_pixels=settings.SKIN_ANALYSIS_MAX_IMAGE_PIXELS,
            )
            decoded_frames.append(decode_upload_image_bgr(raw))
        except ValueError as exc:
            code = str(exc)
            logger.warning("live_scan_frame_validation_failed", extra={**log_extra, "index": index, "error_code": code})
            payload = _rejection_payload(
                rid,
                code,
                "Could not read this image. Try a standard JPG, PNG, or WebP."
                if code == "image_decode_failed"
                else _upload_validation_message(code),
                reason_codes=[code],
                details={"frame_index": index},
            )
            payload["scan_type"] = "live_multi_angle"
            return JSONResponse(status_code=_map_validation_http(code), content=payload)

    result = analyze_live_skin_scan(decoded_frames, parsed_steps, meta)
    http_status = status.HTTP_200_OK if result.get("success") else status.HTTP_422_UNPROCESSABLE_ENTITY
    return JSONResponse(status_code=http_status, content=result)
