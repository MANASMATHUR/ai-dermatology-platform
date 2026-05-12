"""skin_texture_score.py — Overall skin texture quality score from image analysis."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def compute_texture_score(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Compute an AI-estimated skin texture quality score (0=rough, 1=smooth).
    Uses Laplacian variance and local standard deviation as proxies.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "texture_score": None}

    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if skin_mask is not None and skin_mask.shape[:2] == gray.shape:
            mask = skin_mask.astype(bool)
            if mask.sum() == 0:
                return {"error": "empty_mask", "texture_score": None}
            region = gray[mask]
        else:
            region = gray.ravel()

        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(lap.var())

        local_std = float(np.std(region))
        # Higher variance → rougher texture → lower score
        roughness = float(np.clip(lap_var / 800.0, 0.0, 1.0))
        texture_score = round(1.0 - roughness, 4)

        return {
            "texture_score": texture_score,
            "roughness_proxy": round(roughness, 4),
            "laplacian_variance": round(lap_var, 2),
            "local_std": round(local_std, 2),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Texture score computation failed")
        return {"error": str(exc), "texture_score": None}
