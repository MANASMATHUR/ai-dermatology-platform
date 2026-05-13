"""s3_adapter.py — AWS S3 storage adapter (graceful fail if creds missing)."""
from __future__ import annotations
import logging

from backend.app.core.config import settings
from backend.app.services.storage.storage_service import StorageAdapter, StoredFile

logger = logging.getLogger("storage.s3")


class S3Adapter(StorageAdapter):
    def __init__(self) -> None:
        try:
            import boto3
            self._client = boto3.client(
                "s3",
                region_name=settings.S3_REGION or "ap-south-1",
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
            )
            self._bucket = settings.S3_BUCKET
        except ImportError as exc:
            raise RuntimeError("boto3 not installed. pip install boto3") from exc

    async def upload(self, data: bytes, key: str, content_type: str) -> StoredFile:
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
            url = f"https://{self._bucket}.s3.amazonaws.com/{key}"
            return StoredFile(key=key, url=url, size=len(data), adapter="s3")
        except Exception as exc:
            logger.error("S3 upload failed for key=%s: %s", key, exc)
            raise

    async def get_signed_url(self, key: str, expires_in: int = 3600) -> str:
        try:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": key},
                ExpiresIn=expires_in,
            )
        except Exception as exc:
            logger.error("S3 presigned URL failed for key=%s: %s", key, exc)
            raise

    async def delete(self, key: str) -> bool:
        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as exc:
            logger.warning("S3 delete failed for key=%s: %s", key, exc)
            return False
