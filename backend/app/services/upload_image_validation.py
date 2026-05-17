"""Strict image upload validation: magic bytes, extension, declared MIME, pixel budget."""
from __future__ import annotations

from io import BytesIO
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


def upload_extension_allowed(filename: str | None) -> bool:
    """Return True when no extension is present or it is a supported image extension."""
    base = (os.path.basename(filename or "") or "").lower()
    dot = base.rfind(".")
    if dot < 0:
        return True
    return base[dot:] in {".jpg", ".jpeg", ".png", ".webp"}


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
    allowed: dict[str, frozenset[str]] = {
        "jpeg": frozenset({"image/jpeg", "image/jpg", "image/pjpeg"}),
        "png": frozenset({"image/png"}),
        "webp": frozenset({"image/webp"}),
    }
    return d in allowed.get(kind, frozenset())


def declared_type_is_allowed(declared: str | None) -> bool:
    d = (declared or "").lower().strip().split(";")[0].strip()
    if not d or d == "application/octet-stream":
        return True
    return d in {
        "image/jpeg",
        "image/jpg",
        "image/pjpeg",
        "image/png",
        "image/webp",
    }


def decode_upload_image_bgr(raw: bytes) -> "np.ndarray":
    """Decode upload bytes with PIL, honoring EXIF orientation, then return OpenCV BGR."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
        import cv2
        import numpy as np
    except Exception as exc:  # pragma: no cover - dependency import failure is environmental
        raise ValueError("image_decode_failed") from exc

    try:
        with Image.open(BytesIO(raw)) as image:
            image.verify()
        with Image.open(BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")
            rgb = np.asarray(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("image_decode_failed") from exc

    if rgb.size == 0 or rgb.ndim != 3:
        raise ValueError("image_decode_failed")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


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

    if not declared_type_is_allowed(declared_content_type):
        raise ValueError("unsupported_file_type")

    if not upload_extension_allowed(original_filename):
        raise ValueError("unsupported_file_type")

    kind = sniff_image_kind(raw)
    if kind is None:
        raise ValueError("unsupported_file_type")

    declared = (declared_content_type or "").lower().strip().split(";")[0].strip()
    if declared and declared != "application/octet-stream" and not declared_type_matches_kind(declared, kind):
        raise ValueError("content_type_mismatch")

    if not extension_matches_kind(original_filename, kind):
        raise ValueError("extension_mismatch")

    img = decode_upload_image_bgr(raw)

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
