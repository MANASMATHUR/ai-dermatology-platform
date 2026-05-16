"""Full segmentation pipeline producing all required shape-compatible masks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.postprocessing import clean_mask, write_mask_artifact
from backend.app.ai.models.segmentation.bisenet_face_parser import BiSeNetFaceParser
from backend.app.ai.models.segmentation.exclusion_mask_generator import ExclusionMaskGenerator
from backend.app.ai.models.segmentation.region_mask_generator import RegionMaskGenerator
from backend.app.ai.models.segmentation.unet_skin_segmenter import UNetSkinSegmenter


class FullSegmentationPipeline:
    def __init__(self) -> None:
        self.face_parser = BiSeNetFaceParser()
        self.skin_segmenter = UNetSkinSegmenter()
        self.exclusions = ExclusionMaskGenerator()
        self.regions = RegionMaskGenerator()

    def run(self, image_bgr: np.ndarray, face_bbox: list[int] | None, landmarks: dict[str, Any], scan_dir: Path) -> dict[str, Any]:
        h, w = image_bgr.shape[:2]
        parsed = self.face_parser.parse(image_bgr, face_bbox)
        skin = self.skin_segmenter.segment(image_bgr, face_bbox)
        face_mask = parsed.get("face_mask")
        if face_mask is None or not np.any(face_mask):
            face_mask = np.zeros((h, w), dtype=np.uint8)
            if face_bbox:
                x1, y1, x2, y2 = [int(v) for v in face_bbox]
                cv2.ellipse(face_mask, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, int((y2 - y1) * .58)), 0, 0, 360, 255, -1)
        skin_mask = clean_mask(skin["mask"])
        exclusions = self.exclusions.generate(image_bgr, face_mask, face_bbox, landmarks)
        exclusion_union = np.zeros((h, w), dtype=np.uint8)
        for mask in exclusions.values():
            exclusion_union = cv2.bitwise_or(exclusion_union, mask)
        clean_skin = cv2.bitwise_and(skin_mask, cv2.bitwise_not(exclusion_union))
        if np.any(face_mask):
            clean_skin = cv2.bitwise_and(clean_skin, face_mask)
        region_masks = self.regions.generate((h, w), landmarks, face_bbox)
        for key, mask in list(region_masks.items()):
            region_masks[key] = cv2.bitwise_and(mask, clean_skin)
        masks = {
            "face_mask": face_mask,
            "skin_mask": skin_mask,
            "clean_skin_mask": clean_skin,
            **{f"{k}_mask": v for k, v in region_masks.items()},
        }
        mask_urls = {name: write_mask_artifact(scan_dir, name, mask) for name, mask in masks.items()}
        exclusion_urls = {name: write_mask_artifact(scan_dir, f"exclusion_{name}", mask) for name, mask in exclusions.items()}
        return {
            "face_parser": {k: v for k, v in parsed.items() if k not in ("labels", "face_mask")},
            "skin_segmenter": {k: v for k, v in skin.items() if k != "mask"},
            "masks": masks,
            "mask_urls": mask_urls,
            "exclusion_masks": exclusions,
            "exclusion_mask_urls": exclusion_urls,
            "region_masks": region_masks,
            "skin_mask_quality": {
                "coverage_ratio": round(float(np.mean(clean_skin > 0)), 4),
                "shape": [h, w],
                "status": "available" if np.any(clean_skin) else "empty",
            },
        }
