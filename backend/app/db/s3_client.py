"""s3_client.py — AWS S3 adapter with graceful degradation."""
from __future__ import annotations
import logging
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger("db.s3")

_client = None


def _is_configured() -> bool:
    return bool(settings.S3_BUCKET and settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY)


def get_client():
    global _client
    if _client is not None:
        return _client
    if not _is_configured():
        logger.warning("S3 not configured — AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET required")
        return None
    try:
        import boto3
        _client = boto3.client(
            "s3",
            region_name=settings.S3_REGION or "us-east-1",
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
        )
        return _client
    except Exception as exc:
        logger.warning("S3 client init failed: %s", exc)
        return None


def upload(data: bytes, key: str, content_type: str = "image/jpeg") -> dict[str, Any]:
    """Upload bytes to S3. Returns {url, key} or {error}."""
    client = get_client()
    if client is None:
        return {"error": "s3_not_configured", "url": None, "key": key}
    try:
        client.put_object(Bucket=settings.S3_BUCKET, Key=key, Body=data, ContentType=content_type)
        url = f"https://{settings.S3_BUCKET}.s3.amazonaws.com/{key}"
        return {"url": url, "key": key}
    except Exception as exc:
        logger.warning("S3 upload failed key=%s: %s", key, exc)
        return {"error": str(exc), "url": None, "key": key}


def get_signed_url(key: str, expires_in: int = 3600) -> str | None:
    client = get_client()
    if client is None:
        return None
    try:
        return client.generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.S3_BUCKET, "Key": key},
            ExpiresIn=expires_in,
        )
    except Exception as exc:
        logger.warning("S3 signed URL failed: %s", exc)
        return None


def delete(key: str) -> bool:
    client = get_client()
    if client is None:
        return False
    try:
        client.delete_object(Bucket=settings.S3_BUCKET, Key=key)
        return True
    except Exception as exc:
        logger.warning("S3 delete failed: %s", exc)
        return False


def ping() -> bool:
    client = get_client()
    if client is None:
        return False
    try:
        client.head_bucket(Bucket=settings.S3_BUCKET)
        return True
    except Exception as exc:
        logger.warning("S3 ping failed: %s", exc)
        return False
