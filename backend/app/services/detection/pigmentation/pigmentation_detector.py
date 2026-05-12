"""pigmentation_detector.py — General pigmentation analysis using LAB color space."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_pigmentation(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate overall pigmentation irregularity using LAB color variance.
    High variance in L* and b* channels indicates uneven pigmentation.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "pigmentation_score": None}

    try:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0]
        b = lab[:, :, 2]

        if skin_mask is not None and skin_mask.shape[:2] == image_bgr.shape[:2]:
            mask = skin_mask.astype(bool)
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=bool)

        L_vals = L[mask]
        b_vals = b[mask]

        if L_vals.size == 0:
            return {"error": "no_skin_pixels", "pigmentation_score": None}

        L_std = float(np.std(L_vals))
        b_std = float(np.std(b_vals))

        # Pigmentation irregularity proxy: combined std of L* and b*
        pigmentation_score = round(float(np.clip((L_std / 40.0 + b_std / 30.0) / 2.0, 0.0, 1.0)), 4)

        return {
            "pigmentation_score": pigmentation_score,
            "L_std": round(L_std, 2),
            "b_std": round(b_std, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Pigmentation detection failed")
        return {"error": str(exc), "pigmentation_score": None}
