"""pore_analysis.py — Proxy pore visibility estimation using morphological analysis."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def analyze_pores(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate pore visibility as an AI visual proxy.
    Uses morphological top-hat transform to detect small dark spots.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "pore_visibility_score": None}

    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        if skin_mask is not None and skin_mask.shape[:2] == gray.shape:
            mask = skin_mask.astype(bool)
            pore_vals = tophat[mask].astype(np.float32)
        else:
            pore_vals = tophat.ravel().astype(np.float32)

        if pore_vals.size == 0:
            return {"error": "no_skin_pixels", "pore_visibility_score": None}

        mean_response = float(np.mean(pore_vals))
        pore_visibility_score = round(float(np.clip(mean_response / 30.0, 0.0, 1.0)), 4)

        return {
            "pore_visibility_score": pore_visibility_score,
            "mean_tophat_response": round(mean_response, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Pore analysis failed")
        return {"error": str(exc), "pore_visibility_score": None}
