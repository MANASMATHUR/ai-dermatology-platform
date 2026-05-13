"""beard_area_irritation.py — Beard-area irritation visual proxy."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def detect_beard_irritation(chin_crop_bgr: np.ndarray) -> dict[str, Any]:
    """Estimate beard-area irritation from redness proxy. Not a medical diagnosis."""
    if chin_crop_bgr is None or chin_crop_bgr.size == 0:
        return {"beard_irritation_score": None, "error": "empty_image"}
    lab = cv2.cvtColor(chin_crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_mean = float(np.mean(lab[:, :, 1]))
    score = round(float(np.clip((a_mean - 128) / 50.0, 0.0, 1.0)), 4)
    return {
        "beard_irritation_score": score,
        "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
    }
