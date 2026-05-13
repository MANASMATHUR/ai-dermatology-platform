"""local_storage_adapter.py — Writes files to the local filesystem under UPLOAD_DIR."""
from __future__ import annotations
import hashlib
import logging
import os
import time

from backend.app.core.config import settings
from backend.app.services.storage.storage_service import StorageAdapter, StoredFile

logger = logging.getLogger("storage.local")


class LocalStorageAdapter(StorageAdapter):
    def __init__(self) -> None:
        self._base = os.path.realpath(settings.UPLOAD_DIR)

    def _safe_path(self, key: str) -> str:
        """Resolve key to an absolute path strictly under base dir."""
        # Normalise: strip leading slashes, collapse traversal
        clean = os.path.normpath(key.lstrip("/"))
        full = os.path.realpath(os.path.join(self._base, clean))
        if not full.startswith(self._base + os.sep) and full != self._base:
            raise ValueError(f"Path traversal detected for key: {key!r}")
        return full

    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile:
        path = self._safe_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        logger.debug("LocalStorage wrote %d bytes → %s", len(data), path)
        return StoredFile(key=key, url=f"local://{path}", size=len(data), adapter="local")

    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str:
        """Local signed URL: HMAC token over key+expiry (for dev use only)."""
        import hmac
        expiry = int(time.time()) + expires_in
        token = hmac.new(
            settings.SECRET_KEY.encode(),
            f"{key}:{expiry}".encode(),
            hashlib.sha256,
        ).hexdigest()[:16]
        return f"/api/v1/files/{key}?token={token}&exp={expiry}"

    async def delete(self, key: str) -> bool:
        path = self._safe_path(key)
        try:
            os.remove(path)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("LocalStorage delete failed for %s: %s", key, exc)
            return False
