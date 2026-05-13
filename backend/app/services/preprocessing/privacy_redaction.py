"""privacy_redaction.py — Redact non-face regions for privacy-safe storage."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def redact_background(
    image_bgr: np.ndarray,
    face_bbox: list[int] | None = None,
    blur_strength: int = 51,
) -> dict[str, Any]:
    """
    Blur or black-out everything outside the face bounding box.

    Args:
        image_bgr: Full BGR image.
        face_bbox: [x1, y1, x2, y2]. If None, blurs entire image.
        blur_strength: Gaussian blur kernel size (odd number).

    Returns:
        JSON-safe dict with 'redacted' image (ndarray).
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"redacted": None, "error": "empty_image"}

    if blur_strength % 2 == 0:
        blur_strength += 1

    blurred = cv2.GaussianBlur(image_bgr, (blur_strength, blur_strength), 0)

    if face_bbox is None:
        return {"redacted": blurred, "method": "full_blur"}

    x1, y1, x2, y2 = face_bbox
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    result = blurred.copy()
    result[y1:y2, x1:x2] = image_bgr[y1:y2, x1:x2]

    return {
        "redacted": result,
        "method": "background_blur",
        "face_bbox": [x1, y1, x2, y2],
    }


def redact_identifiers(
    image_bgr: np.ndarray,
    regions_to_redact: list[list[int]] | None = None,
) -> np.ndarray:
    """
    Black out specific rectangular regions (e.g., text, ID numbers).

    Args:
        image_bgr: BGR image.
        regions_to_redact: List of [x1, y1, x2, y2] regions to black out.

    Returns:
        Modified image with regions blacked out.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    result = image_bgr.copy()
    for region in (regions_to_redact or []):
        if len(region) == 4:
            x1, y1, x2, y2 = region
            result[y1:y2, x1:x2] = 0
    return result
