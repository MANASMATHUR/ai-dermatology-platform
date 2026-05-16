from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class RednessAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        a = lab[:, :, 1]
        base = np.median(a[clean_skin_mask > 0]) if np.any(clean_skin_mask) else np.median(a)
        red = ((a.astype(np.float32) > base + 10) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": "hsv_lab_redness_analysis",
            "method": "hsv_lab_redness_analysis",
            "label": "AI-estimated redness/sensitivity visual indicators",
            "confidence": round(min(1.0, area_ratio(red, clean_skin_mask) * 8.0), 4),
            "redness_area_ratio": round(area_ratio(red, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(red, regions),
            "mask_url": write_mask_artifact(scan_dir, "redness_mask", red),
            "heatmap_url": write_heatmap_artifact(scan_dir, "redness_heatmap", a),
            "_mask": red,
        }
