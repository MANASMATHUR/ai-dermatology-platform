"""Generate exclusion masks for non-skin facial/background areas."""
from __future__ import annotations

import cv2
import numpy as np


EXCLUSION_NAMES = ("hair", "lips", "eyes", "eyebrows", "beard", "moustache", "teeth", "glasses", "background")


class ExclusionMaskGenerator:
    def generate(
        self,
        image_bgr: np.ndarray,
        face_mask: np.ndarray,
        face_bbox: list[int] | None,
        landmarks: dict,
    ) -> dict[str, np.ndarray]:
        h, w = image_bgr.shape[:2]
        masks = {name: np.zeros((h, w), dtype=np.uint8) for name in EXCLUSION_NAMES}
        masks["background"] = cv2.bitwise_not(face_mask) if face_mask is not None and face_mask.size else masks["background"]
        if face_bbox and len(face_bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in face_bbox]
            fw, fh = max(1, x2 - x1), max(1, y2 - y1)
            masks["hair"][max(0, y1 - int(0.25 * fh)) : y1 + int(0.18 * fh), max(0, x1) : min(w, x2)] = 255
            masks["lips"][y1 + int(0.66 * fh) : y1 + int(0.80 * fh), x1 + int(0.28 * fw) : x1 + int(0.72 * fw)] = 255
            masks["moustache"][y1 + int(0.58 * fh) : y1 + int(0.68 * fh), x1 + int(0.28 * fw) : x1 + int(0.72 * fw)] = 255
            masks["beard"][y1 + int(0.72 * fh) : min(h, y2 + int(0.08 * fh)), max(0, x1) : min(w, x2)] = 255
            masks["eyes"][y1 + int(0.30 * fh) : y1 + int(0.45 * fh), x1 + int(0.16 * fw) : x1 + int(0.84 * fw)] = 255
            masks["eyebrows"][y1 + int(0.22 * fh) : y1 + int(0.34 * fh), x1 + int(0.14 * fw) : x1 + int(0.86 * fw)] = 255
            masks["teeth"][y1 + int(0.68 * fh) : y1 + int(0.76 * fh), x1 + int(0.36 * fw) : x1 + int(0.64 * fw)] = 255
        return masks
