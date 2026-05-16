from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class DrynessAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        texture = cv2.Laplacian(gray, cv2.CV_32F)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        rough = ((np.abs(texture) > np.percentile(np.abs(texture)[clean_skin_mask > 0], 78) if np.any(clean_skin_mask) else False) & (hsv[:, :, 1] < 115) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": "opencv_texture_roughness_analysis",
            "method": "opencv_texture_roughness_analysis",
            "label": "AI-estimated dryness/flakiness visual indicators",
            "confidence": round(min(1.0, area_ratio(rough, clean_skin_mask) * 8.0), 4),
            "roughness_area_ratio": round(area_ratio(rough, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(rough, regions),
            "mask_url": write_mask_artifact(scan_dir, "dryness_texture_mask", rough),
            "heatmap_url": write_heatmap_artifact(scan_dir, "dryness_texture_heatmap", np.abs(texture)),
            "_mask": rough,
        }
