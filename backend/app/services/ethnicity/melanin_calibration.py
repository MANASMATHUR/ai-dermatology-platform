"""melanin_calibration.py — Melanin index proxy and adaptive threshold calibration."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def estimate_melanin_index(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    """
    Estimate a melanin index proxy using the red/green channel ratio in skin pixels.
    Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "melanin_index": None}

    try:
        b, g, r = cv2.split(image_bgr.astype(np.float32))

        if skin_mask is not None and skin_mask.shape[:2] == image_bgr.shape[:2]:
            mask = skin_mask.astype(bool)
        else:
            mask = np.ones(image_bgr.shape[:2], dtype=bool)

        r_vals = r[mask]
        g_vals = g[mask]

        if r_vals.size == 0:
            return {"error": "no_skin_pixels", "melanin_index": None}

        # Melanin proxy: log(1/R) - log(1/G) ≈ log(G/R)
        eps = 1e-6
        melanin_index = float(np.mean(np.log((g_vals + eps) / (r_vals + eps))))
        melanin_index_norm = round(float(np.clip((melanin_index + 1.0) / 2.0, 0.0, 1.0)), 4)

        return {
            "melanin_index": melanin_index_norm,
            "raw_melanin_log_ratio": round(melanin_index, 4),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Melanin index estimation failed")
        return {"error": str(exc), "melanin_index": None}
