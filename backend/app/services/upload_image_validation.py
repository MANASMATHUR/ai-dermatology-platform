"""Strict image upload validation: magic bytes, extension, declared MIME, pixel budget."""
from __future__ import annotations

import os
import re
from typing import Final

# Safe filename: basename only, no path segments, limited charset
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,200}$")

_JPEG_MAGIC: Final[bytes] = b"\xff\xd8\xff"
_PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_RIFF: Final[bytes] = b"RIFF"
_WEBP: Final[bytes] = b"WEBP"


def sanitize_upload_filename(name: str | None) -> str | None:
    """Return basename only if it looks safe; otherwise None (do not persist raw paths)."""
    if not name or not isinstance(name, str):
        return None
    base = os.path.basename(name.strip())
    if not base or base in (".", "..") or "/" in name or "\\" in name:
        return None
    if not _SAFE_NAME_RE.match(base):
        return "upload.bin"
    return base


def sniff_image_kind(raw: bytes) -> str | None:
    """Return 'jpeg' | 'png' | 'webp' | None from leading bytes."""
    if len(raw) < 12:
        return None
    if raw[:3] == _JPEG_MAGIC:
        return "jpeg"
    if raw[:8] == _PNG_MAGIC:
        return "png"
    if raw[:4] == _RIFF and len(raw) >= 12 and raw[8:12] == _WEBP:
        return "webp"
    return None


def extension_matches_kind(filename: str | None, kind: str | None) -> bool:
    if not kind:
        return False
    base = (os.path.basename(filename or "") or "").lower()
    dot = base.rfind(".")
    if dot < 0:
        return True
    ext = base[dot:]
    allowed: dict[str, frozenset[str]] = {
        "jpeg": frozenset({".jpg", ".jpeg"}),
        "png": frozenset({".png"}),
        "webp": frozenset({".webp"}),
    }
    return ext in allowed.get(kind, frozenset())


def declared_type_matches_kind(declared: str, kind: str | None) -> bool:
    if not kind:
        return False
    d = (declared or "").lower().strip().split(";")[0].strip()
    return {
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
    }.get(kind) == d


def validate_upload_bytes(
    raw: bytes,
    *,
    declared_content_type: str | None,
    original_filename: str | None,
    max_bytes: int,
    max_pixels: int,
) -> tuple[str, str]:
    """
    Returns (normalized_mime, kind) or raises ValueError with a safe user-facing code.

    normalized_mime is one of image/jpeg, image/png, image/webp.
    """
    if not raw:
        raise ValueError("empty_file")
    if len(raw) > max_bytes:
        raise ValueError("file_too_large")

    kind = sniff_image_kind(raw)
    if kind is None:
        raise ValueError("not_an_image")

    if not declared_type_matches_kind(declared_content_type or "", kind):
        raise ValueError("content_type_mismatch")

    if not extension_matches_kind(original_filename, kind):
        raise ValueError("extension_mismatch")

    import cv2
    import numpy as np

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError("decode_failed")

    if len(img.shape) == 2:
        h, w = int(img.shape[0]), int(img.shape[1])
    elif len(img.shape) >= 3:
        h, w = int(img.shape[0]), int(img.shape[1])
    else:
        raise ValueError("decode_failed")
    pixels = h * w
    if pixels > max_pixels:
        raise ValueError("image_too_large")

    mime = {"jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}[kind]
    return mime, kind
