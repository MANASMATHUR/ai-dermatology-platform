"""background_masker.py — Classical background masking using GrabCut or skin mask."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def mask_background(
    image_bgr: np.ndarray,
    face_bbox: list[int] | None = None,
    method: str = "skin",
) -> dict[str, Any]:
    """
    Mask background pixels, keeping only the face/skin region.

    Args:
        image_bgr: BGR image.
        face_bbox: Optional [x1, y1, x2, y2] to guide GrabCut.
        method: 'skin' (YCrCb skin mask) or 'grabcut' (requires bbox).

    Returns:
        JSON-safe dict with 'masked' image (ndarray) and 'mask' (ndarray).
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"masked": None, "mask": None, "error": "empty_image"}

    if method == "grabcut" and face_bbox is not None:
        masked, mask = _grabcut_mask(image_bgr, face_bbox)
    else:
        masked, mask = _skin_mask(image_bgr)

    return {
        "masked": masked,
        "mask": mask,
        "method": method,
        "coverage": round(float(np.sum(mask > 0) / max(mask.size, 1)), 3),
    }


def _skin_mask(image_bgr: np.ndarray):
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    mask = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).astype(np.uint8) * 255
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    masked = cv2.bitwise_and(image_bgr, image_bgr, mask=mask)
    return masked, mask


def _grabcut_mask(image_bgr: np.ndarray, bbox: list[int]):
    x1, y1, x2, y2 = bbox
    h, w = image_bgr.shape[:2]
    rect = (max(0, x1), max(0, y1), min(w - x1, x2 - x1), min(h - y1, y2 - y1))
    if rect[2] <= 0 or rect[3] <= 0:
        return _skin_mask(image_bgr)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    mask = np.zeros(image_bgr.shape[:2], np.uint8)
    try:
        cv2.grabCut(image_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        masked = cv2.bitwise_and(image_bgr, image_bgr, mask=fg_mask)
        return masked, fg_mask
    except Exception:
        return _skin_mask(image_bgr)
