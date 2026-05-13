"""file_validation.py — File size, extension, and MIME type validation for uploads."""
from __future__ import annotations
import os
from fastapi import UploadFile, HTTPException

# Max sizes in bytes
MAX_IMAGE_SIZE = 10 * 1024 * 1024   # 10 MB
MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB
MAX_SCAN_SIZE = 50 * 1024 * 1024    # 50 MB
MAX_DOC_SIZE = 20 * 1024 * 1024     # 20 MB

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
ALLOWED_SCAN_EXTENSIONS = {".obj", ".ply", ".stl", ".glb", ".gltf"}
ALLOWED_DOC_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}

ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/webm"}
ALLOWED_DOC_MIMES = {"application/pdf", "image/jpeg", "image/png"}


def _ext(filename: str) -> str:
    return os.path.splitext(filename.lower())[1]


def _sanitize_filename(filename: str) -> str:
    """Strip path components and dangerous characters from a filename."""
    name = os.path.basename(filename)
    return "".join(c for c in name if c.isalnum() or c in "._-")


async def validate_image(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(400, f"Image extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(400, f"Image MIME type '{file.content_type}' not allowed")
    data = await file.read()
    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(413, f"Image exceeds {MAX_IMAGE_SIZE // 1024 // 1024} MB limit")
    return data


async def validate_video(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(400, f"Video extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_VIDEO_MIMES:
        raise HTTPException(400, f"Video MIME type '{file.content_type}' not allowed")
    data = await file.read()
    if len(data) > MAX_VIDEO_SIZE:
        raise HTTPException(413, f"Video exceeds {MAX_VIDEO_SIZE // 1024 // 1024} MB limit")
    return data


async def validate_document(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(400, f"Document extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_DOC_MIMES:
        raise HTTPException(400, f"Document MIME type '{file.content_type}' not allowed")
    data = await file.read()
    if len(data) > MAX_DOC_SIZE:
        raise HTTPException(413, f"Document exceeds {MAX_DOC_SIZE // 1024 // 1024} MB limit")
    return data


def safe_upload_path(base_dir: str, filename: str) -> str:
    """Return an absolute path under base_dir, preventing path traversal."""
    safe_name = _sanitize_filename(filename) or "upload"
    path = os.path.realpath(os.path.join(base_dir, safe_name))
    if not path.startswith(os.path.realpath(base_dir)):
        raise HTTPException(400, "Invalid filename")
    return path
