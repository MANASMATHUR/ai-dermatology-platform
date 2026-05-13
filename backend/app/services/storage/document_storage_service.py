"""document_storage_service.py — Health document upload via storage adapter."""
from __future__ import annotations
import logging
import uuid
from typing import Any

from backend.app.services.storage.storage_service import StoredFile, get_storage_adapter
from backend.app.services.storage.image_metadata_service import save_upload_metadata

logger = logging.getLogger("storage.document")


async def store_document(
    data: bytes,
    original_filename: str,
    content_type: str,
    user_id: str,
    category: str = "document",  # "prescription" | "lab_report" | "document"
) -> dict[str, Any]:
    """Upload a document via the active storage adapter and persist metadata."""
    ext = original_filename.rsplit(".", 1)[-1].lower() if "." in original_filename else "bin"
    key = f"documents/{user_id}/{uuid.uuid4()}.{ext}"

    adapter = get_storage_adapter()
    stored: StoredFile = await adapter.upload(data, key, content_type)

    metadata = {
        "user_id": user_id,
        "category": category,
        "key": stored.key,
        "url": stored.url,
        "size": stored.size,
        "adapter": stored.adapter,
        "content_type": content_type,
        "original_filename": original_filename,
    }
    doc_id = await save_upload_metadata(metadata)

    return {
        "id": doc_id,
        "key": stored.key,
        "url": stored.url,
        "size": stored.size,
        "adapter": stored.adapter,
        "category": category,
    }
