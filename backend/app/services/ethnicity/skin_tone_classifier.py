"""skin_tone_classifier.py — Fitzpatrick skin tone classification from image color analysis."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ITA (Individual Typology Angle) thresholds for Fitzpatrick scale
# Reference: Del Bino et al. 2006
_FITZPATRICK_ITA_THRESHOLDS = [
    (55.0, "I",   "Very light"),
    (41.0, "II",  "Light"),
    (28.0, "III", "Medium light"),
    (10.0, "IV",  "Medium"),
    (-30.0, "V",  "Dark"),
]
_FITZPATRICK_VI = ("VI", "Very dark")


def classify_skin_tone(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Classify Fitzpatrick skin tone using Individual Typology Angle (ITA) from LAB color space.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "fitzpatrick_type": None}

    try:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        # OpenCV LAB: L in [0,255], a/b in [0,255] (shifted by 128)
        L = lab[:, :, 0] * (100.0 / 255.0)
        b = (lab[:, :, 2] - 128.0)

        if skin_mask is not None and skin_mask.shape[:2] == image_bgr.shape[:2]:
            mask = skin_mask.astype(bool)
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=bool)

        L_vals = L[mask]
        b_vals = b[mask]

        if L_vals.size == 0:
            return {"error": "no_skin_pixels", "fitzpatrick_type": None}

        mean_L = float(np.mean(L_vals))
        mean_b = float(np.mean(b_vals))

        # ITA = arctan((L - 50) / b) * (180 / pi)
        if abs(mean_b) < 1e-6:
            mean_b = 1e-6
        ita = float(np.degrees(np.arctan((mean_L - 50.0) / mean_b)))

        fitzpatrick_type, description = _FITZPATRICK_VI
        for threshold, ftype, desc in _FITZPATRICK_ITA_THRESHOLDS:
            if ita > threshold:
                fitzpatrick_type, description = ftype, desc
                break

        return {
            "fitzpatrick_type": fitzpatrick_type,
            "description": description,
            "ita_angle": round(ita, 2),
            "mean_L": round(mean_L, 2),
            "mean_b": round(mean_b, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Skin tone classification failed")
        return {"error": str(exc), "fitzpatrick_type": None}
