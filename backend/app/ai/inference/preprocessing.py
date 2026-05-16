"""Shared image preprocessing helpers for inference modules."""
from __future__ import annotations

import cv2
import numpy as np


def ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("invalid_image")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("invalid_image_shape")
    return image


def resize_for_model(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    image = ensure_bgr_uint8(image)
    h, w = image.shape[:2]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), (h, w)


def mask_shape(mask: np.ndarray) -> list[int]:
    return [int(mask.shape[0]), int(mask.shape[1])]
