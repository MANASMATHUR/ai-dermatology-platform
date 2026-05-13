"""upload.py — File upload routes: image, video, 3D scan, document."""
from __future__ import annotations
import logging
import uuid

from fastapi import APIRouter, Depends, UploadFile, File

from backend.app.api.deps import get_current_user
from backend.app.services.storage.file_validation import (
    validate_image, validate_video, validate_scan, validate_document,
)
from backend.app.services.storage.storage_service import get_storage_adapter
from backend.app.services.storage.image_metadata_service import save_upload_metadata

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/upload", tags=["upload"])


async def _store(data: bytes, subdir: str, ext: str, content_type: str, user_id: str, category: str) -> dict:
    key = f"{subdir}/{user_id}/{uuid.uuid4()}{ext}"
    adapter = get_storage_adapter()
    stored = await adapter.upload(data, key, content_type)
    meta_id = await save_upload_metadata({
        "user_id": user_id,
        "category": category,
        "key": stored.key,
        "url": stored.url,
        "size": stored.size,
        "adapter": stored.adapter,
        "content_type": content_type,
    })
    logger.info("Uploaded %s key=%s user=%s", category, stored.key, user_id)
    return {
        "success": True,
        "id": meta_id,
        "key": stored.key,
        "url": stored.url,
        "size": stored.size,
        "adapter": stored.adapter,
    }


@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_image(file)
    import os
    ext = os.path.splitext(file.filename or ".jpg")[1].lower()
    return await _store(data, "images", ext, file.content_type or "image/jpeg",
                        current_user.get("sub", "anon"), "images")


@router.post("/video")
async def upload_video(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_video(file)
    import os
    ext = os.path.splitext(file.filename or ".mp4")[1].lower()
    return await _store(data, "videos", ext, file.content_type or "video/mp4",
                        current_user.get("sub", "anon"), "videos")


@router.post("/scan")
async def upload_scan(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Upload a 3D scan file (obj, ply, stl, glb, gltf, pcd, e57, xyz, pts)."""
    data = await validate_scan(file)
    import os
    ext = os.path.splitext(file.filename or ".ply")[1].lower()
    return await _store(data, "3d_scans", ext, file.content_type or "application/octet-stream",
                        current_user.get("sub", "anon"), "3d_scans")


@router.post("/document")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_document(file)
    import os
    ext = os.path.splitext(file.filename or ".pdf")[1].lower()
    return await _store(data, "documents", ext, file.content_type or "application/pdf",
                        current_user.get("sub", "anon"), "documents")
