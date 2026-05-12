"""quality_gate.py — Frame quality gate for real-time scanning pipeline."""
from __future__ import annotations
from typing import Any
import numpy as np


BLUR_THRESHOLD = 80.0
MIN_BRIGHTNESS = 55.0
MAX_BRIGHTNESS = 225.0
MIN_FACE_COVERAGE = 0.08   # face must cover at least 8% of frame area
MAX_FACE_COVERAGE = 0.85


def run_quality_gate(
    image_bgr: np.ndarray,
    face_bbox: list[int] | None = None,
) -> dict[str, Any]:
    """
    Run all quality checks on a single frame.

    Returns:
        {
            "pass": bool,
            "quality_score": float 0-1,
            "issues": list[str],
            "guidance": list[str],
            "blur_score": float,
            "brightness": float,
        }
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"pass": False, "quality_score": 0.0, "issues": ["empty_frame"], "guidance": []}

    import cv2

    issues: list[str] = []
    guidance: list[str] = []
    h, w = image_bgr.shape[:2]

    # Blur
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < BLUR_THRESHOLD:
        issues.append("blurry")
        guidance.append("hold_still")

    # Brightness
    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS:
        issues.append("too_dark")
        guidance.append("improve_lighting")
    elif brightness > MAX_BRIGHTNESS:
        issues.append("overexposed")
        guidance.append("reduce_lighting")

    # Face coverage
    if face_bbox is not None:
        x1, y1, x2, y2 = face_bbox
        face_area = (x2 - x1) * (y2 - y1)
        frame_area = h * w
        coverage = face_area / max(frame_area, 1)
        if coverage < MIN_FACE_COVERAGE:
            issues.append("face_too_small")
            guidance.append("move_closer")
        elif coverage > MAX_FACE_COVERAGE:
            issues.append("face_too_large")
            guidance.append("move_farther")
    else:
        issues.append("no_face_detected")
        guidance.append("look_straight")

    blur_norm = min(blur_score / 300.0, 1.0)
    brightness_norm = min(brightness / 180.0, 1.0) if brightness > 0 else 0.0
    quality_score = round(blur_norm * 0.6 + brightness_norm * 0.4, 4)

    return {
        "pass": len(issues) == 0,
        "quality_score": quality_score,
        "issues": issues,
        "guidance": guidance,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 1),
    }
