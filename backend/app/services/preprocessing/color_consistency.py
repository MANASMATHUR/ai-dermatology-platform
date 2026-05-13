"""color_consistency.py — Gray-world white balance for consistent skin tone analysis."""
from __future__ import annotations
import cv2
import numpy as np


def correct_white_balance(image_bgr: np.ndarray) -> np.ndarray:
    """Scale each channel so its mean equals the overall mean. Reduces color cast."""
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    img = image_bgr.astype(np.float32)
    means = [cv2.mean(img[:, :, i])[0] for i in range(3)]
    overall = sum(means) / 3.0
    if overall == 0:
        return image_bgr
    for i in range(3):
        img[:, :, i] = np.clip(img[:, :, i] * (overall / max(means[i], 1e-6)), 0, 255)
    return img.astype(np.uint8)
