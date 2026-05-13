"""upload.py — File upload routes with validation."""
from __future__ import annotations
import logging
import os
import uuid

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException

from backend.app.api.deps import get_current_user
from backend.app.core.config import settings
from backend.app.services.storage.file_validation import validate_image, validate_video, validate_document, safe_upload_path

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/upload", tags=["upload"])


def _save_local(data: bytes, subdir: str, filename: str) -> str:
    dest_dir = os.path.join(settings.UPLOAD_DIR, subdir)
    os.makedirs(dest_dir, exist_ok=True)
    path = safe_upload_path(dest_dir, filename)
    with open(path, "wb") as f:
        f.write(data)
    return path


@router.post("/image")
async def upload_image(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_image(file)
    ext = os.path.splitext(file.filename or ".jpg")[1].lower()
    filename = f"{uuid.uuid4()}{ext}"
    path = _save_local(data, "images", filename)
    logger.info("Image uploaded: %s by user %s", filename, current_user.get("sub"))
    return {"success": True, "filename": filename, "size": len(data)}


@router.post("/video")
async def upload_video(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_video(file)
    ext = os.path.splitext(file.filename or ".mp4")[1].lower()
    filename = f"{uuid.uuid4()}{ext}"
    path = _save_local(data, "videos", filename)
    logger.info("Video uploaded: %s by user %s", filename, current_user.get("sub"))
    return {"success": True, "filename": filename, "size": len(data)}


@router.post("/document")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    data = await validate_document(file)
    ext = os.path.splitext(file.filename or ".pdf")[1].lower()
    filename = f"{uuid.uuid4()}{ext}"
    path = _save_local(data, "documents", filename)
    logger.info("Document uploaded: %s by user %s", filename, current_user.get("sub"))
    return {"success": True, "filename": filename, "size": len(data)}
