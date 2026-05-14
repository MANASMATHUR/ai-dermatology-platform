"""supabase_client.py — Supabase storage/auth client with graceful degradation."""
from __future__ import annotations
import logging
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger("db.supabase")

_client = None   # supabase.Client | None

BUCKET_IMAGES = "scan-images"
BUCKET_OVERLAYS = "scan-overlays"


def _is_configured() -> bool:
    return bool(settings.SUPABASE_URL and settings.SUPABASE_KEY)


def get_client():
    """
    Return a Supabase client, or None if not configured / package not installed.
    Callers must handle None gracefully.
    """
    global _client
    if _client is not None:
        return _client
    if not _is_configured():
        logger.warning("Supabase not configured — SUPABASE_URL and SUPABASE_KEY must be set.")
        return None
    try:
        from supabase import create_client
        _client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
        logger.info("Supabase client initialised")
        return _client
    except ImportError:
        logger.warning("supabase package not installed. pip install supabase")
        return None
    except Exception as exc:
        logger.warning("Supabase client init failed: %s", exc)
        return None


def upload_file(bucket: str, path: str, data: bytes, content_type: str = "image/jpeg") -> dict[str, Any]:
    """
    Upload bytes to a Supabase Storage bucket.

    Returns:
        {"url": str} on success (no raw storage paths exposed to clients when signed/public URL is used).
        {"error": str, "url": None} on failure.
    """
    client = get_client()
    if client is None:
        return {"error": "supabase_not_configured", "url": None}
    try:
        client.storage.from_(bucket).upload(path, data, {"content-type": content_type, "upsert": "true"})
        if settings.STORAGE_USE_SIGNED_URLS:
            signed = client.storage.from_(bucket).create_signed_url(path, settings.STORAGE_SIGNED_URL_EXPIRES_SECONDS)
            if isinstance(signed, dict):
                url = signed.get("signedURL") or signed.get("signedUrl") or signed.get("signed_url")
            else:
                url = str(signed) if signed else None
            if not url:
                return {"error": "signed_url_failed", "url": None}
        else:
            url = client.storage.from_(bucket).get_public_url(path)
        return {"url": url}
    except Exception:
        logger.warning("Supabase upload failed bucket=%s", bucket)
        return {"error": "upload_failed", "url": None}


def get_public_url(bucket: str, path: str) -> str | None:
    client = get_client()
    if client is None:
        return None
    try:
        return client.storage.from_(bucket).get_public_url(path)
    except Exception as exc:
        logger.warning("Supabase get_public_url failed: %s", exc)
        return None


def delete_file(bucket: str, path: str) -> bool:
    client = get_client()
    if client is None:
        return False
    try:
        client.storage.from_(bucket).remove([path])
        return True
    except Exception:
        logger.warning("Supabase delete failed bucket=%s", bucket)
        return False


def ping() -> bool:
    """Return True if Supabase is reachable (URL configured and client initialised)."""
    return get_client() is not None
