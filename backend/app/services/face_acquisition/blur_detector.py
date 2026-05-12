"""blur_detector.py — Laplacian-based blur detection for frame quality gating."""
from __future__ import annotations
import cv2
import numpy as np


def compute_blur_score(image_bgr: np.ndarray) -> float:
    """Return Laplacian variance. Higher = sharper. Threshold ~100 for acceptable quality."""
    if image_bgr is None or image_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_blurry(image_bgr: np.ndarray, threshold: float = 100.0) -> bool:
    return compute_blur_score(image_bgr) < threshold
