from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class PoreAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        detail = cv2.absdiff(gray, blur)
        mask = ((detail > np.percentile(detail[clean_skin_mask > 0], 82) if np.any(clean_skin_mask) else detail > 255) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": "opencv_texture_analysis",
            "method": "opencv_texture_analysis_region_masks",
            "label": "AI-estimated pore visibility indicators",
            "confidence": round(min(1.0, area_ratio(mask, clean_skin_mask) * 8.0), 4),
            "visibility_area_ratio": round(area_ratio(mask, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(mask, regions),
            "mask_url": write_mask_artifact(scan_dir, "pore_visibility_mask", mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "pore_visibility_heatmap", detail),
            "_mask": mask,
        }
