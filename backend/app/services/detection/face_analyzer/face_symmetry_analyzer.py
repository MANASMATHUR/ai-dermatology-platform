"""face_symmetry_analyzer.py — Estimate facial symmetry from landmarks for glow-up planning."""
from __future__ import annotations
from typing import Any
import numpy as np

# Paired landmark indices (left, right) from MediaPipe FaceMesh 468-point model
_SYMMETRY_PAIRS: list[tuple[int, int]] = [
    (33, 263),   # eye corners
    (130, 359),  # outer eye
    (234, 454),  # cheek
    (61, 291),   # mouth corners
    (58, 288),   # jaw
    (116, 345),  # cheek mid
    (70, 300),   # brow
    (105, 334),  # brow inner
]


def analyze_symmetry(
    landmarks_normalized: list[tuple[float, float]] | None,
    image_width: int = 1,
    image_height: int = 1,
) -> dict[str, Any]:
    """
    Estimate facial symmetry score (0=asymmetric, 1=symmetric) from landmark pairs.
    Used for glow-up planning — not a medical assessment.

    Args:
        landmarks_normalized: List of (x, y) normalized [0,1] coords from MediaPipe.
        image_width: Image width in pixels (for pixel-space distance).
        image_height: Image height in pixels.

    Returns:
        JSON-safe dict with symmetry_score and per-pair deviations.
    """
    if not landmarks_normalized or len(landmarks_normalized) < 468:
        return {
            "symmetry_score": None,
            "error": "insufficient_landmarks",
            "note": "AI-estimated visual indicator — not a clinical assessment.",
        }

    pts = [(x * image_width, y * image_height) for x, y in landmarks_normalized]

    # Face midline: average x of nose tip (landmark 1) and chin (152)
    mid_x = (pts[1][0] + pts[152][0]) / 2.0

    deviations: list[float] = []
    pair_results: list[dict[str, Any]] = []

    for left_idx, right_idx in _SYMMETRY_PAIRS:
        lx, ly = pts[left_idx]
        rx, ry = pts[right_idx]

        # Distance from midline should be equal for symmetric face
        left_dist = abs(lx - mid_x)
        right_dist = abs(rx - mid_x)
        deviation = abs(left_dist - right_dist) / max(image_width, 1)
        deviations.append(deviation)
        pair_results.append({
            "pair": [left_idx, right_idx],
            "deviation": round(deviation, 4),
        })

    mean_dev = float(np.mean(deviations)) if deviations else 0.0
    # Symmetry score: 1 = perfect, 0 = highly asymmetric
    symmetry_score = round(float(np.clip(1.0 - mean_dev * 20.0, 0.0, 1.0)), 4)

    return {
        "symmetry_score": symmetry_score,
        "mean_deviation": round(mean_dev, 4),
        "pairs_analyzed": len(pair_results),
        "note": "AI-estimated visual indicator for glow-up planning — not a clinical assessment.",
    }
