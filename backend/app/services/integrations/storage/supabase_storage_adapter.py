"""supabase_storage_adapter.py — Supabase Storage adapter (graceful fail if creds missing)."""
from __future__ import annotations
import logging

from backend.app.core.config import settings
from backend.app.services.storage.storage_service import StorageAdapter, StoredFile

logger = logging.getLogger("storage.supabase")

_DEFAULT_BUCKET = "uploads"


class SupabaseStorageAdapter(StorageAdapter):
    def __init__(self) -> None:
        try:
            from supabase import create_client
            self._client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
            self._storage = self._client.storage
        except ImportError as exc:
            raise RuntimeError("supabase package not installed. pip install supabase") from exc

    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile:
        try:
            self._storage.from_(_DEFAULT_BUCKET).upload(
                key, data, {"content-type": content_type, "upsert": "true"}
            )
            url = self._storage.from_(_DEFAULT_BUCKET).get_public_url(key)
            return StoredFile(key=key, url=url, size=len(data), adapter="supabase")
        except Exception as exc:
            logger.error("Supabase upload failed for key=%s: %s", key, exc)
            raise

    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str:
        try:
            result = self._storage.from_(_DEFAULT_BUCKET).create_signed_url(key, expires_in)
            return result.get("signedURL", "")
        except Exception as exc:
            logger.error("Supabase signed URL failed for key=%s: %s", key, exc)
            raise

    async def delete(self, key: str) -> bool:
        try:
            self._storage.from_(_DEFAULT_BUCKET).remove([key])
            return True
        except Exception as exc:
            logger.warning("Supabase delete failed for key=%s: %s", key, exc)
            return False
