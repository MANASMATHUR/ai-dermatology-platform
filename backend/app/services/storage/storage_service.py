"""storage_service.py — StorageAdapter ABC and adapter factory."""
from __future__ import annotations
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from backend.app.core.config import settings

logger = logging.getLogger("storage.service")


@dataclass
class StoredFile:
    key: str          # storage path / object key
    url: str          # public or signed URL
    size: int         # bytes
    adapter: str      # adapter name used


class StorageAdapter(ABC):
    @abstractmethod
    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile: ...

    @abstractmethod
    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str: ...

    @abstractmethod
    async def delete(self, key: str) -> bool: ...


def get_storage_adapter() -> StorageAdapter:
    """Return the appropriate adapter based on available credentials."""
    from backend.app.services.integrations.storage.local_storage_adapter import LocalStorageAdapter

    if settings.CLOUDINARY_URL and not settings.CLOUDINARY_URL.startswith("cloudinary://api_key"):
        try:
            from backend.app.services.integrations.storage.cloudinary_adapter import CloudinaryAdapter
            return CloudinaryAdapter()
        except Exception as exc:
            logger.warning("Cloudinary adapter unavailable: %s — falling back to local", exc)

    if settings.AWS_SECRET_ACCESS_KEY and settings.S3_BUCKET:
        try:
            from backend.app.services.integrations.storage.s3_adapter import S3Adapter
            return S3Adapter()
        except Exception as exc:
            logger.warning("S3 adapter unavailable: %s — falling back to local", exc)

    if settings.SUPABASE_URL and settings.SUPABASE_KEY and not settings.SUPABASE_KEY.startswith("your-"):
        try:
            from backend.app.services.integrations.storage.supabase_storage_adapter import SupabaseStorageAdapter
            return SupabaseStorageAdapter()
        except Exception as exc:
            logger.warning("Supabase storage adapter unavailable: %s — falling back to local", exc)

    return LocalStorageAdapter()
