"""realtime_heatmap_stream.py — Lightweight heatmap metadata for real-time streaming."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def generate_redness_heatmap_meta(
    face_crop_bgr: np.ndarray,
    grid_size: int = 8,
) -> dict[str, Any]:
    """
    Compute a coarse redness heatmap grid for real-time overlay.
    Returns a grid of normalized redness values (0-1) rather than a full image,
    keeping the payload small for WebSocket streaming.

    Args:
        face_crop_bgr: Cropped face BGR image.
        grid_size: Number of grid cells per axis.

    Returns:
        JSON-safe dict with grid data.
    """
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return {"grid": None, "error": "empty_image"}

    resized = cv2.resize(face_crop_bgr, (grid_size * 8, grid_size * 8), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32) / 255.0

    # Redness: hue near 0 or 180 with decent saturation
    redness = np.where(
        ((h_ch <= 15) | (h_ch >= 165)) & (s_ch > 0.2),
        s_ch,
        0.0,
    )

    cell_h = resized.shape[0] // grid_size
    cell_w = resized.shape[1] // grid_size
    grid: list[list[float]] = []
    for row in range(grid_size):
        grid_row: list[float] = []
        for col in range(grid_size):
            cell = redness[row * cell_h:(row + 1) * cell_h, col * cell_w:(col + 1) * cell_w]
            grid_row.append(round(float(np.mean(cell)), 3))
        grid.append(grid_row)

    return {
        "grid": grid,
        "grid_size": grid_size,
        "type": "redness",
        "disclaimer": "AI-estimated visual indicator — not a clinical assessment.",
    }


def generate_heatmap_stream_payload(
    face_crop_bgr: np.ndarray,
) -> dict[str, Any]:
    """
    Aggregate lightweight heatmap data for a single frame.
    Suitable for inclusion in WebSocket frame_result events.
    """
    if face_crop_bgr is None or face_crop_bgr.size == 0:
        return {}
    return {
        "redness_grid": generate_redness_heatmap_meta(face_crop_bgr),
    }
