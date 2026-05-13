"""image_normalization.py — Resize and pixel-normalize images for the analysis pipeline."""
from __future__ import annotations
import cv2
import numpy as np

TARGET_SIZE = (512, 512)


def normalize_image(image_bgr: np.ndarray, target_size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """Resize to target_size and normalize pixel values to [0, 1] float32."""
    if image_bgr is None or image_bgr.size == 0:
        return np.zeros((*target_size, 3), dtype=np.float32)
    resized = cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def denormalize_image(image_float: np.ndarray) -> np.ndarray:
    """Convert [0,1] float32 back to uint8 BGR."""
    return (np.clip(image_float, 0.0, 1.0) * 255).astype(np.uint8)
