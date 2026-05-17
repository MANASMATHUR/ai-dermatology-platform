"""face_detector.py — Lightweight face detection wrapper for face_acquisition pipeline."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.ai.face.face_detector import detect_face_bbox as detect_filtered_face_bbox


def detect_face_bbox(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Detect face bounding boxes using MediaPipe Face Detection when available.
    Falls back to OpenCV Haar cascade. Returns JSON-safe dict including
    ``num_faces``, ``multi_face``, and heuristics for side-profile / covering.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "bbox": None, "confidence": None, "num_faces": 0}

    result = dict(detect_filtered_face_bbox(image_bgr))
    bbox = result.get("bbox")
    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        result["face_width_px"] = max(1, x2 - x1)
        result["face_height_px"] = max(1, y2 - y1)
    method = str(result.get("method") or "")
    if method.startswith("mediapipe"):
        result["backend"] = "mediapipe"
    elif method.startswith("opencv_haar"):
        result["backend"] = "haar"
    else:
        result["backend"] = method or "not_detected"
    return result
