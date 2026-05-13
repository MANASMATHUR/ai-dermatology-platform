"""skin_tone_calibration.py — Skin tone calibration hook for preprocessing pipeline."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def calibrate_skin_tone(
    image_bgr: np.ndarray,
    fitzpatrick_estimate: int | None = None,
) -> dict[str, Any]:
    """
    Calibration hook: measure dominant skin tone from face region and
    return calibration metadata for downstream analysis.

    Args:
        image_bgr: BGR face image (already cropped to face region preferred).
        fitzpatrick_estimate: Optional Fitzpatrick scale estimate (1-6).

    Returns:
        JSON-safe calibration dict.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"calibrated": False, "error": "empty_image"}

    # Sample skin pixels using YCrCb skin mask
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)

    skin_pixels = image_bgr[skin_mask]
    if len(skin_pixels) < 50:
        return {"calibrated": False, "note": "insufficient_skin_pixels"}

    mean_bgr = skin_pixels.mean(axis=0).tolist()
    mean_lab = cv2.cvtColor(
        np.array([[mean_bgr]], dtype=np.uint8), cv2.COLOR_BGR2LAB
    )[0][0].tolist()

    # Estimate Fitzpatrick if not provided
    if fitzpatrick_estimate is None:
        l_val = mean_lab[0]
        if l_val > 200:
            fitzpatrick_estimate = 1
        elif l_val > 170:
            fitzpatrick_estimate = 2
        elif l_val > 140:
            fitzpatrick_estimate = 3
        elif l_val > 110:
            fitzpatrick_estimate = 4
        elif l_val > 80:
            fitzpatrick_estimate = 5
        else:
            fitzpatrick_estimate = 6

    return {
        "calibrated": True,
        "mean_bgr": [round(v, 1) for v in mean_bgr],
        "mean_lab": [round(v, 1) for v in mean_lab],
        "fitzpatrick_estimate": fitzpatrick_estimate,
        "skin_pixel_count": int(np.sum(skin_mask)),
        "note": "AI-estimated visual indicator — not a clinical skin type assessment.",
    }
