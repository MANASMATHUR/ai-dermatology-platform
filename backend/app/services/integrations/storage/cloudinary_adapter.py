"""cloudinary_adapter.py — Cloudinary storage adapter (graceful fail if creds missing)."""
from __future__ import annotations
import logging

from backend.app.core.config import settings
from backend.app.services.storage.storage_service import StorageAdapter, StoredFile

logger = logging.getLogger("storage.cloudinary")


class CloudinaryAdapter(StorageAdapter):
    def __init__(self) -> None:
        try:
            import cloudinary
            import cloudinary.uploader
            cloudinary.config(cloudinary_url=settings.CLOUDINARY_URL)
            self._uploader = cloudinary.uploader
            self._cloudinary = cloudinary
        except ImportError as exc:
            raise RuntimeError("cloudinary package not installed. pip install cloudinary") from exc

    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile:
        try:
            result = self._uploader.upload(
                data,
                public_id=key.replace("/", "_"),
                resource_type="auto",
                overwrite=True,
            )
            return StoredFile(
                key=key,
                url=result.get("secure_url", ""),
                size=result.get("bytes", len(data)),
                adapter="cloudinary",
            )
        except Exception as exc:
            logger.error("Cloudinary upload failed for key=%s: %s", key, exc)
            raise

    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str:
        try:
            import cloudinary.utils
            url, _ = cloudinary.utils.cloudinary_url(
                key.replace("/", "_"),
                sign_url=True,
                expires_at=int(__import__("time").time()) + expires_in,
            )
            return url
        except Exception as exc:
            logger.error("Cloudinary signed URL failed for key=%s: %s", key, exc)
            raise

    async def delete(self, key: str) -> bool:
        try:
            result = self._uploader.destroy(key.replace("/", "_"), resource_type="auto")
            return result.get("result") == "ok"
        except Exception as exc:
            logger.warning("Cloudinary delete failed for key=%s: %s", key, exc)
            return False
