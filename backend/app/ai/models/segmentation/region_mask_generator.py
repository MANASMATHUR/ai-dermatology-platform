"""Generate facial region polygon/ROI masks from MediaPipe Face Mesh output."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.face.region_mapper import build_region_map


REGION_NAMES = (
    "forehead",
    "left_cheek",
    "right_cheek",
    "nose",
    "chin",
    "jawline",
    "under_eye_left",
    "under_eye_right",
    "upper_lip_area",
)


class RegionMaskGenerator:
    def generate(self, image_shape: tuple[int, int], landmarks: dict[str, Any], face_bbox: list[int] | None) -> dict[str, np.ndarray]:
        h, w = image_shape
        out = {name: np.zeros((h, w), dtype=np.uint8) for name in REGION_NAMES}
        region_map = build_region_map(landmarks)
        for name, box in (region_map.get("regions") or {}).items():
            mapped = "upper_lip_area" if name == "upper_lip" else name
            if mapped not in out:
                continue
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
            out[mapped][max(0, y1): min(h, y2), max(0, x1): min(w, x2)] = 255
        if not any(np.any(m) for m in out.values()) and face_bbox and len(face_bbox) == 4:
            self._fallback_regions(out, face_bbox, h, w)
        out["t_zone"] = cv2.bitwise_or(out["forehead"], out["nose"])
        return out

    @staticmethod
    def _fallback_regions(out: dict[str, np.ndarray], bbox: list[int], h: int, w: int) -> None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        boxes = {
            "forehead": (x1 + int(.18 * fw), y1, x1 + int(.82 * fw), y1 + int(.25 * fh)),
            "left_cheek": (x1, y1 + int(.35 * fh), x1 + int(.42 * fw), y1 + int(.70 * fh)),
            "right_cheek": (x1 + int(.58 * fw), y1 + int(.35 * fh), x2, y1 + int(.70 * fh)),
            "nose": (x1 + int(.38 * fw), y1 + int(.28 * fh), x1 + int(.62 * fw), y1 + int(.66 * fh)),
            "chin": (x1 + int(.25 * fw), y1 + int(.72 * fh), x1 + int(.75 * fw), y2),
            "jawline": (x1, y1 + int(.68 * fh), x2, y2),
            "under_eye_left": (x1 + int(.16 * fw), y1 + int(.38 * fh), x1 + int(.42 * fw), y1 + int(.50 * fh)),
            "under_eye_right": (x1 + int(.58 * fw), y1 + int(.38 * fh), x1 + int(.84 * fw), y1 + int(.50 * fh)),
            "upper_lip_area": (x1 + int(.30 * fw), y1 + int(.58 * fh), x1 + int(.70 * fw), y1 + int(.70 * fh)),
        }
        for name, (a, b, c, d) in boxes.items():
            out[name][max(0, b): min(h, d), max(0, a): min(w, c)] = 255
