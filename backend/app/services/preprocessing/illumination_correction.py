"""illumination_correction.py — CLAHE-based illumination correction."""
from __future__ import annotations
import cv2
import numpy as np


def correct_illumination(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE to the L channel of LAB. Improves local contrast without over-brightening."""
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    corrected = cv2.merge([clahe.apply(lightness), a, b])
    return cv2.cvtColor(corrected, cv2.COLOR_LAB2BGR)
