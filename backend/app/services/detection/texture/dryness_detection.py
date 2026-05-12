"""dryness_detection.py — Skin dryness/oiliness estimation from image reflectance proxies."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_dryness(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate skin dryness and oiliness from visual proxies.

    Dryness proxy: high local texture variance + low saturation.
    Oiliness proxy: high specular highlights (bright spots in V channel).
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "dryness_score": None, "oiliness_score": None}

    try:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if skin_mask is not None and skin_mask.shape[:2] == gray.shape:
            mask = skin_mask.astype(bool)
        else:
            mask = np.ones(gray.shape, dtype=bool)

        if mask.sum() == 0:
            return {"error": "empty_mask", "dryness_score": None, "oiliness_score": None}

        # Dryness: low saturation + high texture variance
        mean_sat = float(np.mean(s_channel[mask]))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        dryness_score = round(float(np.clip((1.0 - mean_sat / 255.0) * 0.5 + np.clip(lap_var / 800.0, 0, 1) * 0.5, 0, 1)), 4)

        # Oiliness: fraction of very bright pixels (specular highlights)
        bright_thresh = 230.0
        oily_pixels = int(np.sum(v_channel[mask] > bright_thresh))
        oiliness_score = round(float(np.clip(oily_pixels / max(mask.sum(), 1), 0.0, 1.0)), 4)

        return {
            "dryness_score": dryness_score,
            "oiliness_score": oiliness_score,
            "mean_saturation": round(mean_sat, 2),
            "laplacian_variance": round(lap_var, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Dryness detection failed")
        return {"error": str(exc), "dryness_score": None, "oiliness_score": None}
