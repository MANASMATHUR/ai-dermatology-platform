"""image_storage_service.py — Supabase image and overlay upload/retrieval service."""
from __future__ import annotations
import logging
import time
import uuid
from typing import Any

import cv2
import numpy as np

from backend.app.db import supabase_client
from backend.app.db.supabase_client import BUCKET_IMAGES, BUCKET_OVERLAYS

logger = logging.getLogger("storage.image")

MAX_IMAGE_DIMENSION = 1920   # Resize before storage to cap bandwidth


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 85) -> bytes | None:
    """Encode a BGR numpy array to JPEG bytes."""
    try:
        h, w = image_bgr.shape[:2]
        if max(h, w) > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / max(h, w)
            image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
        _, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()
    except Exception as exc:
        logger.warning("Image encode failed: %s", exc)
        return None


def _storage_path(user_id: str, scan_id: str, suffix: str) -> str:
    return f"{user_id}/{scan_id}/{suffix}"


async def upload_scan_image(
    image_bgr: np.ndarray,
    user_id: str,
    scan_id: str | None = None,
) -> dict[str, Any]:
    """
    Upload a scan image to Supabase Storage.

    Returns:
        {"url": str, "path": str, "scan_id": str} on success.
        {"error": str, "url": None, "scan_id": str} on failure.
    """
    scan_id = scan_id or str(uuid.uuid4())[:12]
    jpeg = _encode_jpeg(image_bgr)
    if jpeg is None:
        return {"error": "encode_failed", "url": None, "scan_id": scan_id}

    path = _storage_path(user_id, scan_id, "original.jpg")
    result = supabase_client.upload_file(BUCKET_IMAGES, path, jpeg, "image/jpeg")
    return {**result, "scan_id": scan_id}


async def upload_overlay(
    overlay_data: dict[str, Any],
    user_id: str,
    scan_id: str,
    overlay_type: str = "heatmap",
) -> dict[str, Any]:
    """
    Upload overlay metadata (JSON) to Supabase Storage.
    Overlays are stored as JSON blobs, not raw images.

    Returns:
        {"url": str, "path": str} on success.
        {"error": str, "url": None} on failure.
    """
    import json
    path = _storage_path(user_id, scan_id, f"{overlay_type}.json")
    try:
        data = json.dumps(overlay_data, default=str).encode()
    except Exception as exc:
        return {"error": f"serialise_failed: {exc}", "url": None}

    result = supabase_client.upload_file(BUCKET_OVERLAYS, path, data, "application/json")
    return result


def get_scan_image_url(user_id: str, scan_id: str) -> str | None:
    """Return the public URL for a stored scan image."""
    path = _storage_path(user_id, scan_id, "original.jpg")
    return supabase_client.get_public_url(BUCKET_IMAGES, path)


def get_overlay_url(user_id: str, scan_id: str, overlay_type: str = "heatmap") -> str | None:
    path = _storage_path(user_id, scan_id, f"{overlay_type}.json")
    return supabase_client.get_public_url(BUCKET_OVERLAYS, path)


async def delete_scan_assets(user_id: str, scan_id: str) -> dict[str, bool]:
    """Delete all stored assets for a scan."""
    img_path = _storage_path(user_id, scan_id, "original.jpg")
    overlay_path = _storage_path(user_id, scan_id, "heatmap.json")
    return {
        "image_deleted": supabase_client.delete_file(BUCKET_IMAGES, img_path),
        "overlay_deleted": supabase_client.delete_file(BUCKET_OVERLAYS, overlay_path),
    }
