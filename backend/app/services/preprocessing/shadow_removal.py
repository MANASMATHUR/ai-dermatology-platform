"""shadow_removal.py — Basic shadow attenuation via morphological normalization."""
from __future__ import annotations
import cv2
import numpy as np


def remove_shadows(image_bgr: np.ndarray, kernel_size: int = 31) -> np.ndarray:
    """
    Attenuate shadows using morphological background estimation.
    Divides each channel by its estimated background (large-kernel dilation).
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    result = np.zeros_like(image_bgr, dtype=np.uint8)
    for i in range(3):
        ch = image_bgr[:, :, i].astype(np.float32)
        bg = cv2.dilate(image_bgr[:, :, i], kernel).astype(np.float32)
        norm = np.clip((ch / np.maximum(bg, 1.0)) * 128.0, 0, 255)
        result[:, :, i] = norm.astype(np.uint8)
    return result
