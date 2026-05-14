"""Map MediaPipe-ish indices to named facial regions (AI-estimated ROIs)."""
from __future__ import annotations

from typing import Any

# Approximate Face Mesh vertex index ranges (subset) — coarse ROIs, not clinical anatomy.
_REGION_IDX: dict[str, list[int]] = {
    "forehead": list(range(10, 30)),
    "left_cheek": list(range(116, 140)),
    "right_cheek": list(range(345, 370)),
    "nose": list(range(1, 20)),
    "chin": list(range(175, 200)),
    "jawline": list(range(150, 180)),
    "under_eye_left": list(range(33, 50)),
    "under_eye_right": list(range(263, 280)),
    "upper_lip": list(range(0, 15)),
}


def landmarks_to_pixel_regions(
    landmarks_norm: list[list[float]] | None,
    w: int,
    h: int,
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    if not landmarks_norm:
        return out
    for name, idxs in _REGION_IDX.items():
        xs: list[float] = []
        ys: list[float] = []
        for i in idxs:
            if i < len(landmarks_norm):
                xs.append(landmarks_norm[i][0] * w)
                ys.append(landmarks_norm[i][1] * h)
        if not xs:
            continue
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        out[name] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return out


def build_region_map(landmark_result: dict[str, Any]) -> dict[str, Any]:
    if not landmark_result.get("available"):
        return {"available": False, "regions": {}, "method": "none"}
    pts = landmark_result["landmarks_norm"]
    w = int(landmark_result.get("image_width", 0))
    h = int(landmark_result.get("image_height", 0))
    regions = landmarks_to_pixel_regions(pts, w, h)
    return {"available": True, "regions": regions, "method": "mediapipe_mesh"}
