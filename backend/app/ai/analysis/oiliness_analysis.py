from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class OilinessAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        hls = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)
        shine = ((hsv[:, :, 1] < 55) & (hls[:, :, 1] > 185) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": "hsv_lab_specular_analysis",
            "method": "hsv_lab_specular_highlight_analysis",
            "label": "AI-estimated oiliness/shine visual indicators",
            "confidence": round(min(1.0, area_ratio(shine, clean_skin_mask) * 12.0), 4),
            "shine_area_ratio": round(area_ratio(shine, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(shine, regions),
            "mask_url": write_mask_artifact(scan_dir, "shine_mask", shine),
            "heatmap_url": write_heatmap_artifact(scan_dir, "shine_heatmap", hls[:, :, 1]),
            "_mask": shine,
        }
