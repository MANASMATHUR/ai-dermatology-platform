"""barrier_damage.py — Proxy skin barrier damage indicator from dryness + redness signals."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def estimate_barrier_damage(
    image_bgr: np.ndarray,
    redness_score: float | None = None,
    dryness_score: float | None = None,
) -> dict[str, Any]:
    """
    Estimate skin barrier damage likelihood from visual proxies.
    Returns JSON-safe dict. Not a medical diagnosis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "barrier_damage_score": None}

    try:
        # Compute local texture roughness as dryness proxy if not provided
        if dryness_score is None:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            dryness_score = float(np.clip(laplacian_var / 500.0, 0.0, 1.0))

        r = float(redness_score) if redness_score is not None else 0.0
        d = float(dryness_score)
        barrier_damage_score = round(0.5 * r + 0.5 * d, 4)

        return {
            "barrier_damage_score": barrier_damage_score,
            "redness_input": round(r, 4),
            "dryness_input": round(d, 4),
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Barrier damage estimation failed")
        return {"error": str(exc), "barrier_damage_score": None}
