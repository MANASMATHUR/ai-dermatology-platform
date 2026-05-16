from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class WrinkleAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        edges = cv2.Canny(enhanced, 70, 150)
        lines = cv2.bitwise_and(edges, clean_skin_mask)
        return {
            "status": "opencv_texture_analysis",
            "method": "opencv_line_texture_analysis_region_masks",
            "label": "AI-estimated wrinkle/fine-line visual indicators",
            "confidence": round(min(1.0, area_ratio(lines, clean_skin_mask) * 18.0), 4),
            "line_density": round(area_ratio(lines, clean_skin_mask), 5),
            "region_scores": region_scores_from_mask(lines, regions),
            "mask_url": write_mask_artifact(scan_dir, "wrinkle_line_mask", lines),
            "heatmap_url": write_heatmap_artifact(scan_dir, "wrinkle_line_heatmap", lines),
            "_mask": lines,
        }
