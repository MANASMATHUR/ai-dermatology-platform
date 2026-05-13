"""mobile_stream_adapter.py — Adapt frame payloads for mobile clients."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


# Mobile clients get a reduced-resolution frame result to save bandwidth
MOBILE_MAX_QUALITY_SCORE_PRECISION = 2
MOBILE_STRIP_FIELDS = {"skin_analysis"}  # heavy fields stripped for mobile


def adapt_for_mobile(frame_result: dict[str, Any]) -> dict[str, Any]:
    """
    Strip heavy fields and reduce precision for mobile WebSocket clients.

    Args:
        frame_result: Full frame analysis result dict.

    Returns:
        Lightweight JSON-safe dict suitable for mobile.
    """
    result = {k: v for k, v in frame_result.items() if k not in MOBILE_STRIP_FIELDS}

    # Round quality score
    if "quality_score" in result:
        result["quality_score"] = round(float(result["quality_score"]), MOBILE_MAX_QUALITY_SCORE_PRECISION)

    # Simplify pose to just frontal flag
    if "pose" in result and isinstance(result["pose"], dict):
        result["pose"] = {"frontal": result["pose"].get("frontal", False)}

    return result


def downscale_frame(image_bgr: np.ndarray, max_dim: int = 480) -> np.ndarray:
    """
    Downscale a frame so its largest dimension is at most max_dim.
    Used before sending preview frames back to mobile clients.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    if max(h, w) <= max_dim:
        return image_bgr
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
