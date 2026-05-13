"""cloudinary_client.py — Cloudinary upload adapter with graceful degradation."""
from __future__ import annotations
import logging
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger("db.cloudinary")


def _is_configured() -> bool:
    return bool(settings.CLOUDINARY_URL)


def _get_cloudinary():
    if not _is_configured():
        return None
    try:
        import cloudinary
        import cloudinary.uploader
        cloudinary.config(cloudinary_url=settings.CLOUDINARY_URL)
        return cloudinary
    except ImportError:
        logger.warning("cloudinary package not installed. pip install cloudinary")
        return None
    except Exception as exc:
        logger.warning("Cloudinary config failed: %s", exc)
        return None


def upload(data: bytes, public_id: str, folder: str = "scans", **kwargs) -> dict[str, Any]:
    """Upload bytes to Cloudinary. Returns {url, public_id} or {error}."""
    cl = _get_cloudinary()
    if cl is None:
        return {"error": "cloudinary_not_configured", "url": None, "public_id": public_id}
    try:
        result = cl.uploader.upload(data, public_id=public_id, folder=folder, **kwargs)
        return {"url": result.get("secure_url"), "public_id": result.get("public_id")}
    except Exception as exc:
        logger.warning("Cloudinary upload failed: %s", exc)
        return {"error": str(exc), "url": None, "public_id": public_id}


def delete(public_id: str) -> bool:
    cl = _get_cloudinary()
    if cl is None:
        return False
    try:
        cl.uploader.destroy(public_id)
        return True
    except Exception as exc:
        logger.warning("Cloudinary delete failed: %s", exc)
        return False


def ping() -> bool:
    return _get_cloudinary() is not None
