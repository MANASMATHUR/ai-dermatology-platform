"""signed_url_service.py — Generate signed/access URLs via the active storage adapter."""
from __future__ import annotations
import logging

from backend.app.services.storage.storage_service import get_storage_adapter

logger = logging.getLogger("storage.signed_url")


async def get_signed_url(key: str, expires_in: int = 3600) -> str:
    """Return a signed (or local dev) URL for the given storage key."""
    adapter = get_storage_adapter()
    try:
        return await adapter.get_signed_url(key, expires_in)
    except Exception as exc:
        logger.error("get_signed_url failed for key=%s: %s", key, exc)
        raise
