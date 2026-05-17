"""file_validation.py — File size, extension, and MIME type validation for uploads."""
from __future__ import annotations
import os
from fastapi import UploadFile, HTTPException

from backend.app.core.config import settings

MAX_IMAGE_SIZE = 10 * 1024 * 1024    # 10 MB
MAX_VIDEO_SIZE = 100 * 1024 * 1024   # 100 MB
MAX_SCAN_SIZE  = 50 * 1024 * 1024    # 50 MB
MAX_DOC_SIZE   = 20 * 1024 * 1024    # 20 MB
MAX_DEPTH_SIZE = 50 * 1024 * 1024    # 50 MB

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_SCAN_EXTENSIONS  = {".obj", ".ply", ".stl", ".glb", ".gltf", ".pcd", ".e57", ".xyz", ".pts"}
ALLOWED_DEPTH_EXTENSIONS = {".npy", ".npz"}
ALLOWED_DOC_EXTENSIONS   = {".pdf", ".jpg", ".jpeg", ".png"}

ALLOWED_IMAGE_MIMES = {
    "image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp",
    "image/heic", "image/heif",
    # iOS often sends these for HEIC
    "image/x-heic", "image/x-heif",
}
ALLOWED_VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/webm"}
ALLOWED_SCAN_MIMES  = {
    "model/obj", "application/octet-stream",
    "model/gltf-binary", "model/gltf+json",
    "application/x-ply", "text/plain",  # .xyz/.pts are plain text
}
ALLOWED_DEPTH_MIMES = {"application/octet-stream", "application/x-npy", "application/x-npz"}
ALLOWED_DOC_MIMES   = {"application/pdf", "image/jpeg", "image/jpg", "image/pjpeg", "image/png"}


def _ext(filename: str) -> str:
    return os.path.splitext(filename.lower())[1]


def _sanitize_filename(filename: str) -> str:
    """Strip path components and dangerous characters from a filename."""
    name = os.path.basename(filename)
    return "".join(c for c in name if c.isalnum() or c in "._-")


def _check_size(data: bytes, max_bytes: int, label: str) -> None:
    if len(data) > max_bytes:
        raise HTTPException(413, f"{label} exceeds {max_bytes // 1024 // 1024} MB limit")


async def _read_upload(file: UploadFile) -> bytes:
    if settings.is_test:
        file.file.seek(0)
        return file.file.read()
    return await file.read()


async def validate_image(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(400, f"Image extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(400, f"Image MIME type '{file.content_type}' not allowed")
    data = await _read_upload(file)
    _check_size(data, MAX_IMAGE_SIZE, "Image")
    return data


async def validate_video(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(400, f"Video extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_VIDEO_MIMES:
        raise HTTPException(400, f"Video MIME type '{file.content_type}' not allowed")
    data = await _read_upload(file)
    _check_size(data, MAX_VIDEO_SIZE, "Video")
    return data


async def validate_scan(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_SCAN_EXTENSIONS:
        raise HTTPException(400, f"3D scan extension '{ext}' not allowed")
    # 3D scan MIME types are inconsistent across clients; only reject clearly wrong ones
    if file.content_type and file.content_type.startswith("image/"):
        raise HTTPException(400, f"3D scan MIME type '{file.content_type}' not allowed")
    data = await _read_upload(file)
    _check_size(data, MAX_SCAN_SIZE, "3D scan")
    return data


async def validate_depth(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_DEPTH_EXTENSIONS:
        raise HTTPException(400, f"Depth array extension '{ext}' not allowed")
    data = await _read_upload(file)
    _check_size(data, MAX_DEPTH_SIZE, "Depth array")
    return data


async def validate_document(file: UploadFile) -> bytes:
    ext = _ext(file.filename or "")
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(400, f"Document extension '{ext}' not allowed")
    if file.content_type and file.content_type not in ALLOWED_DOC_MIMES:
        raise HTTPException(400, f"Document MIME type '{file.content_type}' not allowed")
    data = await _read_upload(file)
    _check_size(data, MAX_DOC_SIZE, "Document")
    return data


def safe_upload_path(base_dir: str, filename: str) -> str:
    """Return an absolute path under base_dir, preventing path traversal."""
    safe_name = _sanitize_filename(filename) or "upload"
    path = os.path.realpath(os.path.join(base_dir, safe_name))
    if not path.startswith(os.path.realpath(base_dir)):
        raise HTTPException(400, "Invalid filename")
    return path
