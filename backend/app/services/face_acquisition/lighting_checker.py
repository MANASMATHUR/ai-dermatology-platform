"""lighting_checker.py — Lighting quality assessment for face acquisition."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def check_lighting(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Assess lighting quality: brightness, overexposure, and uniformity.
    Returns JSON-safe dict with guidance.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"ok": False, "issue": "empty_image", "mean_brightness": None}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_brightness = float(np.mean(gray))
    overexposed_pct = float(np.sum(gray > 240) / gray.size * 100)
    underexposed_pct = float(np.sum(gray < 30) / gray.size * 100)

    if mean_brightness < 60:
        return {"ok": False, "issue": "too_dark", "guidance": "improve_lighting", "mean_brightness": round(mean_brightness, 1)}
    if mean_brightness > 220 or overexposed_pct > 15:
        return {"ok": False, "issue": "overexposed", "guidance": "reduce_lighting", "mean_brightness": round(mean_brightness, 1)}
    if underexposed_pct > 20:
        return {"ok": False, "issue": "uneven_lighting", "guidance": "improve_lighting", "mean_brightness": round(mean_brightness, 1)}

    return {"ok": True, "mean_brightness": round(mean_brightness, 1), "overexposed_pct": round(overexposed_pct, 1)}
