"""redness_map.py — AI-estimated redness/erythema mapping using HSV/LAB color analysis."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def analyze_redness(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate redness distribution from a BGR face image.

    Returns JSON-safe dict. No medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "redness_score": None}

    try:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        a_channel = lab[:, :, 1]  # a* > 128 → redness

        if skin_mask is not None and skin_mask.shape[:2] == image_bgr.shape[:2]:
            mask = skin_mask.astype(bool)
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=bool)

        a_vals = a_channel[mask]
        if a_vals.size == 0:
            return {"error": "no_skin_pixels", "redness_score": None}

        # Normalise a* (range 0-255 in OpenCV LAB) to 0-1 redness proxy
        redness_raw = float(np.mean(a_vals))
        redness_score = round(float(np.clip((redness_raw - 128) / 50, 0.0, 1.0)), 4)

        # Spatial heatmap: percentage of pixels above threshold
        threshold = 148.0
        hot_pixels = int(np.sum(a_channel[mask] > threshold))
        total_pixels = int(a_vals.size)
        affected_area_pct = round(hot_pixels / max(total_pixels, 1) * 100, 2)

        return {
            "redness_score": redness_score,
            "affected_area_pct": affected_area_pct,
            "mean_a_star": round(redness_raw, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Redness analysis failed")
        return {"error": str(exc), "redness_score": None}
