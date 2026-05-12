"""roughness_analysis.py — Skin surface roughness estimation via GLCM texture features."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def analyze_roughness(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate skin roughness using gradient magnitude and local entropy proxy.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "roughness_score": None}

    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)

        if skin_mask is not None and skin_mask.shape[:2] == gray.shape[:2]:
            mask = skin_mask.astype(bool)
            vals = grad_mag[mask]
        else:
            vals = grad_mag.ravel()

        if vals.size == 0:
            return {"error": "no_skin_pixels", "roughness_score": None}

        mean_grad = float(np.mean(vals))
        roughness_score = round(float(np.clip(mean_grad / 60.0, 0.0, 1.0)), 4)

        return {
            "roughness_score": roughness_score,
            "mean_gradient_magnitude": round(mean_grad, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Roughness analysis failed")
        return {"error": str(exc), "roughness_score": None}
