"""facial_region_mapper.py — Map facial regions from MediaPipe landmarks to image masks."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh landmark indices for key facial regions
# Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
REGION_LANDMARKS: dict[str, list[int]] = {
    "forehead":    [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
    "left_cheek":  [116, 123, 147, 213, 192, 214, 210, 211, 32, 208, 199, 428, 262, 431, 430, 394, 395, 369, 396, 175],
    "right_cheek": [345, 352, 376, 433, 416, 434, 430, 431, 262, 428, 199, 208, 32, 211, 210, 169, 170, 140, 171, 175],
    "nose":        [1, 2, 5, 4, 6, 19, 94, 125, 141, 235, 44, 274, 354, 460, 370, 462, 250, 309, 392, 439],
    "chin":        [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338, 10],
    "left_eye":    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "right_eye":   [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "mouth":       [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
}


def map_facial_regions(
    image_bgr: np.ndarray,
    landmarks_normalized: list[tuple[float, float]] | None,
) -> dict[str, Any]:
    """
    Generate binary masks for each facial region using landmark convex hulls.

    Args:
        image_bgr: BGR image.
        landmarks_normalized: List of (x, y) normalized [0,1] landmark coords from MediaPipe.

    Returns:
        JSON-safe dict with region masks as base64 or region bounding boxes.
        Masks are returned as pixel counts and bounding boxes (not raw arrays).
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "regions": {}}

    h, w = image_bgr.shape[:2]
    regions: dict[str, Any] = {}

    if not landmarks_normalized:
        return {"error": "no_landmarks", "regions": {}}

    try:
        pts_px = [(int(x * w), int(y * h)) for x, y in landmarks_normalized]

        for region_name, indices in REGION_LANDMARKS.items():
            valid_pts = [pts_px[i] for i in indices if i < len(pts_px)]
            if len(valid_pts) < 3:
                regions[region_name] = {"error": "insufficient_landmarks"}
                continue

            hull = cv2.convexHull(np.array(valid_pts, dtype=np.int32))
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, hull, 255)

            pixel_count = int(np.sum(mask > 0))
            xs = [p[0] for p in valid_pts]
            ys = [p[1] for p in valid_pts]
            regions[region_name] = {
                "pixel_count": pixel_count,
                "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            }

        return {"regions": regions, "image_size": [w, h]}
    except Exception as exc:
        logger.exception("Facial region mapping failed")
        return {"error": str(exc), "regions": {}}
