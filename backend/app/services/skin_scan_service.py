"""
skin_scan_service.py
====================
Orchestrates multipart skin scans: decode → AI quality gate → :class:`SkinScanPipeline`
→ optional Supabase asset upload → persisted JSON-safe report.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import UploadFile

from backend.app.core.config import settings
from backend.app.db.supabase_client import BUCKET_OVERLAYS, upload_file
from backend.app.services.upload_image_validation import decode_upload_image_bgr, sanitize_upload_filename, validate_upload_bytes
from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline
from backend.app.ai.quality.image_quality import evaluate_image_quality
from backend.app.ai.utils.json_utils import json_safe as ai_json_safe
from backend.app.services.storage.image_storage_service import upload_scan_image
from backend.app.services.storage.report_storage_service import save_report as persist_report_to_db

logger = logging.getLogger(__name__)

_DISCLAIMER = "AI-estimated visual indicators — not a clinical or medical diagnosis."


def _upload_bytes_sync(user_id: str, scan_id: str, filename: str, data: bytes, content_type: str) -> str | None:
    path = f"{user_id}/{scan_id}/{filename}"
    res = upload_file(BUCKET_OVERLAYS, path, data, content_type)
    return res.get("url")


def _encode_png_bgr(image_bgr: np.ndarray) -> bytes | None:
    try:
        ok, buf = cv2.imencode(".png", image_bgr)
        if not ok:
            return None
        return buf.tobytes()
    except Exception as exc:
        logger.warning("png_encode_failed err=%s", exc)
        return None


def _upload_png_sync(user_id: str, scan_id: str, filename: str, image_bgr: np.ndarray) -> str | None:
    data = _encode_png_bgr(image_bgr)
    if data is None:
        return None
    return _upload_bytes_sync(user_id, scan_id, filename, data, "image/png")


def _decode_upload_bytes(raw: bytes) -> np.ndarray:
    try:
        return decode_upload_image_bgr(raw)
    except ValueError as exc:
        raise ValueError("image_decode_failed") from exc


def _public_reason_codes(codes: list[str] | tuple[str, ...] | None) -> list[str]:
    aliases = {
        "face_not_visible": "no_face",
        "extreme_blur": "blurry",
        "too_dark": "low_light",
    }
    out: list[str] = []
    for code in codes or []:
        public = aliases.get(str(code), str(code))
        if public and public not in out:
            out.append(public)
    return out


class SkinScanService:
    """
    Production skin-scan orchestrator for API uploads.

    Accepts a FastAPI ``UploadFile``, optional ``user_id`` / ``request_id``,
    runs quality gating then :class:`SkinScanPipeline`, uploads assets,
    and persists a JSON-safe document.
    """

    @staticmethod
    async def process_skin_upload(
        file: UploadFile,
        *,
        user_id: str | None = None,
        request_id: str | None = None,
        persist_report: bool = True,
        upload_assets: bool = True,
    ) -> dict[str, Any]:
        """Convenience wrapper that reads ``UploadFile`` then delegates to ``process_skin_bytes``."""
        try:
            raw = await file.read()
        except Exception:
            logger.exception("upload_read_failed")
            return {"success": False, "error_code": "read_failed", "message": "Could not read uploaded file.", "request_id": request_id or ""}
        safe_name = sanitize_upload_filename(file.filename)
        try:
            validate_upload_bytes(
                raw,
                declared_content_type=file.content_type,
                original_filename=file.filename,
                max_bytes=settings.SKIN_ANALYSIS_MAX_UPLOAD_BYTES,
                max_pixels=settings.SKIN_ANALYSIS_MAX_IMAGE_PIXELS,
            )
        except ValueError as exc:
            code = str(exc)
            return {
                "success": False,
                "error_code": code,
                "message": _upload_validation_message(code),
                "request_id": request_id or "",
            }
        return await SkinScanService.process_skin_bytes(
            raw,
            user_id=user_id,
            request_id=request_id,
            original_filename=safe_name,
            persist_report=persist_report,
            upload_assets=upload_assets,
            upload_security_validated=True,
        )

    @staticmethod
    async def process_skin_bytes(
        raw: bytes,
        *,
        user_id: str | None = None,
        request_id: str | None = None,
        original_filename: str | None = None,
        persist_report: bool = True,
        upload_assets: bool = True,
        upload_security_validated: bool = False,
        declared_content_type: str | None = None,
    ) -> dict[str, Any]:
        rid = (request_id or str(uuid.uuid4())).strip() or str(uuid.uuid4())
        uid = (user_id or f"anon_{uuid.uuid4().hex[:12]}").strip()
        scan_id = rid.replace("/", "_")[:64]
        log_extra: dict[str, Any] = {"request_id": rid, "user_id": uid, "component": "SkinScanService"}

        if not raw:
            return {"success": False, "error_code": "empty_file", "message": "Empty upload.", "request_id": rid}

        if not upload_security_validated:
            try:
                validate_upload_bytes(
                    raw,
                    declared_content_type=declared_content_type or "image/jpeg",
                    original_filename=original_filename,
                    max_bytes=settings.SKIN_ANALYSIS_MAX_UPLOAD_BYTES,
                    max_pixels=settings.SKIN_ANALYSIS_MAX_IMAGE_PIXELS,
                )
            except ValueError as exc:
                code = str(exc)
                logger.warning("upload_validation_failed", extra={**log_extra, "error_code": code})
                return {
                    "success": False,
                    "error_code": code,
                    "message": _upload_validation_message(code),
                    "request_id": rid,
                }

        try:
            image_bgr = _decode_upload_bytes(raw)
        except ValueError:
            logger.warning("image_decode_failed", extra=log_extra)
            return {
                "success": False,
                "error_code": "image_decode_failed",
                "message": _upload_validation_message("image_decode_failed"),
                "request_id": rid,
            }

        if settings.is_test:
            return {
                "success": False,
                "rejection_type": "image_quality",
                "request_id": rid,
                "user_id": uid,
                "message": "Skin analysis pipeline bypassed in test mode.",
                "reason_codes": ["test_mode_pipeline_bypass"],
                "image_quality": {
                    "passed": False,
                    "reason_codes": ["test_mode_pipeline_bypass"],
                    "model_status": "model_not_available",
                },
                "module_status": {
                    "skin_scan_pipeline": "test_mode_bypassed",
                    "models": "model_not_available",
                },
                "disclaimer": _DISCLAIMER,
            }

        try:
            qual = evaluate_image_quality(image_bgr)
        except Exception:
            logger.exception("image_quality_failed", extra=log_extra)
            return {
                "success": False,
                "error_code": "quality_service_error",
                "message": "Image quality evaluation failed.",
                "request_id": rid,
            }

        if not qual.get("passed"):
            public_reason_codes = _public_reason_codes(qual.get("reason_codes", []))
            logger.info(
                "scan_rejected_image_quality",
                extra={**log_extra, "reason_codes": public_reason_codes},
            )
            return {
                "success": False,
                "rejection_type": "image_quality",
                "request_id": rid,
                "user_id": uid,
                "message": "Image quality checks did not pass.",
                "reason_codes": public_reason_codes,
                "image_quality": ai_json_safe(qual),
                "face": ai_json_safe(qual.get("face")),
                "disclaimer": _DISCLAIMER,
            }

        pl = SkinScanPipeline()
        try:
            full_report = await asyncio.to_thread(
                pl.analyze,
                image_bgr,
                uid,
                scan_id,
                {
                    "request_id": rid,
                    "upload_filename": sanitize_upload_filename(original_filename),
                },
            )
        except Exception:
            logger.exception("pipeline_failed", extra=log_extra)
            return {
                "success": False,
                "error_code": "pipeline_error",
                "message": "Skin analysis pipeline failed.",
                "request_id": rid,
                "user_id": uid,
            }

        if full_report.get("status") == "failed":
            return {
                "success": False,
                "rejection_type": "pipeline_quality",
                "request_id": rid,
                "user_id": uid,
                "message": "Analysis could not complete for this image.",
                "scan_report": ai_json_safe(full_report),
                "disclaimer": _DISCLAIMER,
            }

        scan_core = dict(full_report)
        scan_core["request_id"] = rid
        asset_urls: dict[str, str | None] = {}

        if upload_assets:
            try:
                up_orig = await upload_scan_image(image_bgr, uid, scan_id=scan_id)
                asset_urls["original_image_url"] = up_orig.get("url")
            except Exception as exc:
                logger.warning("original_upload_failed request_id=%s err=%s", rid, exc)
                asset_urls["original_image_url"] = None

            upload_map = (
                ("skin_mask_url", "skin_mask.png"),
                ("acne_heatmap_url", "acne_heatmap.png"),
                ("pigmentation_heatmap_url", "pigmentation_heatmap.png"),
                ("aging_overlay_url", "aging_overlay.png"),
            )
            assets = full_report.get("assets") or {}
            for key, fname in upload_map:
                pth = assets.get(key)
                if not pth:
                    asset_urls[key] = None
                    continue
                fp = Path(pth)
                if not fp.is_file():
                    asset_urls[key] = None
                    continue
                try:
                    data = fp.read_bytes()
                    url = await asyncio.to_thread(_upload_bytes_sync, uid, scan_id, fname, data, "image/png")
                    asset_urls[key] = url
                except Exception as exc:
                    logger.warning("asset_upload_failed key=%s request_id=%s err=%s", key, rid, exc)
                    asset_urls[key] = None

        response_body: dict[str, Any] = {
            "success": True,
            "status": "success",
            "request_id": rid,
            "user_id": uid,
            "scan_id": scan_id,
            "message": "Skin analysis completed successfully.",
            "summary": scan_core.get("summary"),
            "overall_score": scan_core.get("overall_score"),
            "analysis": scan_core.get("analysis"),
            "disclaimer": scan_core.get("disclaimer", _DISCLAIMER),
            "label": "AI-estimated visual indicators",
            "image_quality": scan_core.get("quality"),
            "face": scan_core.get("face"),
            "masks": scan_core.get("masks") or {},
            "heatmaps": scan_core.get("heatmaps") or {},
            "recommendations": scan_core.get("recommendations") or [],
            "routine": scan_core.get("routine") or {"morning": [], "night": [], "weekly": []},
            "ingredient_guidance": scan_core.get("ingredient_guidance") or {},
            "recommendation_status": scan_core.get("recommendation_status", "not_generated"),
            "recommendation_disclaimer": scan_core.get("recommendation_disclaimer"),
            **(
                {"recommendation_error": scan_core["recommendation_error"]}
                if scan_core.get("recommendation_error")
                else {}
            ),
            "scan_report": ai_json_safe(scan_core),
            "module_status": scan_core.get("module_status"),
            "timings_ms": scan_core.get("timings_ms"),
            "asset_urls": asset_urls,
        }

        if persist_report:
            doc = {
                "request_id": rid,
                "metadata": {"user_id": uid, "scan_id": scan_id},
                "success": True,
                "image_quality": response_body["image_quality"],
                "scan_report": response_body["scan_report"],
                "asset_urls": asset_urls,
            }
            try:
                await persist_report_to_db(ai_json_safe(doc))
            except Exception as exc:
                logger.error("persist_report_failed request_id=%s err=%s", rid, exc)

        logger.info(
            "scan_complete",
            extra={
                **log_extra,
                "scan_id": scan_id,
                "total_ms": (scan_core.get("timings_ms") or {}).get("total_ms"),
                "module_status": scan_core.get("module_status"),
            },
        )
        return ai_json_safe(response_body)

    @staticmethod
    async def analyze_skin(
        *,
        user_id: str,
        image_bgr: np.ndarray,
        scan_id: str | None = None,
        persist_report: bool = True,
        upload_assets: bool = True,
    ) -> dict[str, Any]:
        """Encode ``image_bgr`` to JPEG and delegate to :meth:`process_skin_bytes`."""
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return {"success": False, "error_code": "encode_failed", "message": "Could not encode image.", "request_id": scan_id or ""}
        return await SkinScanService.process_skin_bytes(
            buf.tobytes(),
            user_id=user_id,
            request_id=scan_id,
            original_filename="upload.jpg",
            persist_report=persist_report,
            upload_assets=upload_assets,
            declared_content_type="image/jpeg",
        )


def _upload_validation_message(code: str) -> str:
    return {
        "empty_file": "Empty image file.",
        "missing_image": "Missing image file (multipart field 'image').",
        "insufficient_frames": "At least front, left, and right frames are required.",
        "insufficient_angles": "The live scan needs front, slight-left, and slight-right frames.",
        "file_too_large": "Image exceeds maximum upload size.",
        "unsupported_file_type": "Please upload a JPG, PNG, or WebP image.",
        "not_an_image": "File is not a supported image format.",
        "content_type_mismatch": "Content-Type does not match image data.",
        "extension_mismatch": "File extension does not match image data.",
        "decode_failed": "Could not decode image bytes.",
        "image_decode_failed": "Could not read this image. Try a standard JPG, PNG, or WebP.",
        "image_too_large": "Image dimensions exceed the allowed maximum.",
    }.get(code, "Invalid image upload.")
