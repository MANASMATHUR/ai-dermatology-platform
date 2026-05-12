"""frame_quality.py — Composite frame quality gate combining blur and lighting checks."""
from __future__ import annotations
from typing import Any
import numpy as np
from .blur_detector import compute_blur_score, is_blurry
from .lighting_checker import check_lighting


def assess_frame_quality(image_bgr: np.ndarray, blur_threshold: float = 100.0) -> dict[str, Any]:
    """
    Run all quality checks on a frame. Returns a quality score and pass/fail.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"pass": False, "quality_score": 0.0, "issues": ["empty_frame"]}

    issues: list[str] = []
    blur_score = compute_blur_score(image_bgr)
    lighting = check_lighting(image_bgr)

    if blur_score < blur_threshold:
        issues.append("blurry")
    if not lighting["ok"]:
        issues.append(lighting.get("issue", "lighting_issue"))

    # Composite quality score 0-1
    blur_norm = float(min(blur_score / 300.0, 1.0))
    brightness = lighting.get("mean_brightness") or 0.0
    brightness_norm = float(min(brightness / 180.0, 1.0)) if brightness > 0 else 0.0
    quality_score = round((blur_norm * 0.6 + brightness_norm * 0.4), 4)

    return {
        "pass": len(issues) == 0,
        "quality_score": quality_score,
        "blur_score": round(blur_score, 2),
        "lighting": lighting,
        "issues": issues,
    }
