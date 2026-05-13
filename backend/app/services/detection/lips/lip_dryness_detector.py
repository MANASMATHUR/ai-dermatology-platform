"""lip_dryness_detector.py — Lip dryness visual proxy."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def detect_lip_dryness(lip_crop_bgr: np.ndarray) -> dict[str, Any]:
    """Estimate lip dryness from saturation proxy. Not a medical diagnosis."""
    if lip_crop_bgr is None or lip_crop_bgr.size == 0:
        return {"lip_dryness_score": None, "error": "empty_image"}
    hsv = cv2.cvtColor(lip_crop_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    score = round(1.0 - mean_sat / 255.0, 4)
    return {
        "lip_dryness_score": score,
        "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
    }
