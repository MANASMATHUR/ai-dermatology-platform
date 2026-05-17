"""Resize, normalize, CLAHE — returns numpy + JSON-safe meta."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.config.ai_settings import get_ai_settings


def apply_clahe_lab(image_bgr: np.ndarray, clip: float | None = None) -> np.ndarray:
    s = get_ai_settings()
    clip = clip if clip is not None else s.CLAHE_CLIP
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def resize_max_side(image_bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = image_bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return image_bgr, {"resized": False, "width": w, "height": h}
    scale = max_side / m
    nw, nh = int(w * scale), int(h * scale)
    out = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, {"resized": True, "width": nw, "height": nh, "scale": round(scale, 4)}


def preprocess_for_training(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    s = get_ai_settings()
    img, meta = resize_max_side(image_bgr, s.MAX_IMAGE_SIDE)
    img = apply_clahe_lab(img)
    meta["clahe"] = True
    return img, meta
