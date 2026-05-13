"""occlusion_detector.py — Detect face occlusions (glasses, mask, hair, hand)."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np


def detect_occlusions(
    image_bgr: np.ndarray,
    face_bbox: list[int] | None = None,
) -> dict[str, Any]:
    """
    Estimate occlusion level using classical CV heuristics.
    Checks for:
      - Low skin-tone pixel ratio in face region (mask/hand/hair)
      - High edge density in eye region (glasses)

    Returns JSON-safe dict with occlusion flags and guidance.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"occlusion_detected": False, "issues": [], "guidance": [], "error": "empty_image"}

    if face_bbox is None:
        return {"occlusion_detected": False, "issues": [], "guidance": [], "note": "no_face_bbox"}

    x1, y1, x2, y2 = face_bbox
    face_crop = image_bgr[max(0, y1):y2, max(0, x1):x2]
    if face_crop.size == 0:
        return {"occlusion_detected": False, "issues": [], "guidance": []}

    issues: list[str] = []
    guidance: list[str] = []

    # Skin pixel ratio — low ratio suggests occlusion
    skin_ratio = _skin_pixel_ratio(face_crop)
    if skin_ratio < 0.25:
        issues.append("face_covered")
        guidance.append("remove_mask_or_hand")

    # Glasses detection via edge density in upper-face region
    fh = face_crop.shape[0]
    eye_region = face_crop[int(fh * 0.2):int(fh * 0.5), :]
    if eye_region.size > 0:
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_eye, 50, 150)
        edge_density = float(np.sum(edges > 0) / max(edges.size, 1))
        if edge_density > 0.15:
            issues.append("possible_glasses")
            guidance.append("remove_glasses_if_possible")
    else:
        edge_density = 0.0

    return {
        "occlusion_detected": len(issues) > 0,
        "issues": issues,
        "guidance": guidance,
        "skin_ratio": round(skin_ratio, 3),
        "eye_edge_density": round(edge_density, 3),
    }


def _skin_pixel_ratio(face_bgr: np.ndarray) -> float:
    """Estimate fraction of pixels that look like skin in YCrCb space."""
    ycrcb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    return float(np.sum(skin_mask) / max(skin_mask.size, 1))
