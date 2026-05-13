"""face_cropper.py — Crop and pad face region from a full image."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def crop_face(
    image_bgr: np.ndarray,
    bbox: list[int],
    padding_ratio: float = 0.2,
    target_size: tuple[int, int] | None = (512, 512),
) -> dict[str, Any]:
    """
    Crop face from image using bounding box with optional padding.

    Args:
        image_bgr: Full BGR image.
        bbox: [x1, y1, x2, y2] bounding box.
        padding_ratio: Fraction of face size to add as padding on each side.
        target_size: Resize cropped face to this size. None to skip resize.

    Returns:
        JSON-safe dict with 'crop' (ndarray) and metadata.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"crop": None, "error": "empty_image"}
    if not bbox or len(bbox) != 4:
        return {"crop": None, "error": "invalid_bbox"}

    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    fw, fh = x2 - x1, y2 - y1
    pad_x = int(fw * padding_ratio)
    pad_y = int(fh * padding_ratio)

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return {"crop": None, "error": "empty_crop"}

    if target_size is not None:
        crop = cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)

    return {
        "crop": crop,
        "padded_bbox": [cx1, cy1, cx2, cy2],
        "crop_size": list(crop.shape[:2]),
    }
