"""compression_guard.py — Detect and reject over-compressed images."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def check_compression_quality(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Estimate JPEG compression artifacts using DCT block variance.
    Heavily compressed images have low inter-block variance.

    Returns JSON-safe dict with quality assessment.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"acceptable": False, "error": "empty_image"}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    block_size = 8
    variances: list[float] = []

    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y + block_size, x:x + block_size]
            variances.append(float(np.var(block)))

    if not variances:
        return {"acceptable": True, "compression_score": 1.0}

    mean_var = float(np.mean(variances))
    # Low variance across blocks = heavy compression artifacts
    compression_score = float(min(mean_var / 200.0, 1.0))
    acceptable = compression_score > 0.1

    return {
        "acceptable": acceptable,
        "compression_score": round(compression_score, 4),
        "mean_block_variance": round(mean_var, 2),
        "guidance": None if acceptable else "image_quality_too_low_reupload",
    }


def guard_image(image_bgr: np.ndarray, min_score: float = 0.1) -> dict[str, Any]:
    """
    Gate an image through compression quality check.
    Returns result dict with 'pass' key.
    """
    result = check_compression_quality(image_bgr)
    result["pass"] = result.get("acceptable", False) and result.get("compression_score", 0) >= min_score
    return result
