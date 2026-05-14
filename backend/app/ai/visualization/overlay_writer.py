"""Blend overlays for visualization."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.utils.image_io import write_png_bgr


def write_overlay_png(path: Path, image_bgr: np.ndarray, overlay_bgr: np.ndarray, alpha: float = 0.45) -> str | None:
    if image_bgr is None or overlay_bgr is None:
        return None
    if overlay_bgr.shape[:2] != image_bgr.shape[:2]:
        overlay_bgr = cv2.resize(overlay_bgr, (image_bgr.shape[1], image_bgr.shape[0]))
    out = cv2.addWeighted(image_bgr, 1.0 - alpha, overlay_bgr, alpha, 0)
    return str(path.resolve()) if write_png_bgr(path, out) else None
