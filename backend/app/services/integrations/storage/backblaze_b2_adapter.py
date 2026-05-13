"""backblaze_b2_adapter.py — Backblaze B2 storage adapter via S3-compatible API."""
from __future__ import annotations
import logging

from backend.app.core.config import settings
from backend.app.services.storage.storage_service import StorageAdapter, StoredFile

logger = logging.getLogger("storage.b2")

# B2 S3-compatible endpoint; set B2_ENDPOINT and B2_BUCKET in env to use
_B2_ENDPOINT = __import__("os").environ.get("B2_ENDPOINT", "")
_B2_BUCKET   = __import__("os").environ.get("B2_BUCKET", "")
_B2_KEY_ID   = __import__("os").environ.get("B2_KEY_ID", "")
_B2_APP_KEY  = __import__("os").environ.get("B2_APP_KEY", "")


class BackblazeB2Adapter(StorageAdapter):
    def __init__(self) -> None:
        if not (_B2_ENDPOINT and _B2_BUCKET and _B2_KEY_ID and _B2_APP_KEY):
            raise RuntimeError(
                "Backblaze B2 credentials missing. Set B2_ENDPOINT, B2_BUCKET, B2_KEY_ID, B2_APP_KEY."
            )
        try:
            import boto3
            self._client = boto3.client(
                "s3",
                endpoint_url=_B2_ENDPOINT,
                aws_access_key_id=_B2_KEY_ID,
                aws_secret_access_key=_B2_APP_KEY,
            )
            self._bucket = _B2_BUCKET
        except ImportError as exc:
            raise RuntimeError("boto3 not installed. pip install boto3") from exc

    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile:
        try:
            self._client.put_object(Bucket=self._bucket, Key=key, Body=data, ContentType=content_type)
            url = f"{_B2_ENDPOINT}/{self._bucket}/{key}"
            return StoredFile(key=key, url=url, size=len(data), adapter="backblaze_b2")
        except Exception as exc:
            logger.error("B2 upload failed for key=%s: %s", key, exc)
            raise

    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str:
        try:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": key},
                ExpiresIn=expires_in,
            )
        except Exception as exc:
            logger.error("B2 presigned URL failed for key=%s: %s", key, exc)
            raise

    async def delete(self, key: str) -> bool:
        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as exc:
            logger.warning("B2 delete failed for key=%s: %s", key, exc)
            return False
