from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, lab_channels, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact


class UVDamageAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        l_channel, _, b_channel = lab_channels(image_bgr)
        texture = cv2.Laplacian(l_channel, cv2.CV_32F)
        pig = np.abs(l_channel.astype(np.float32) - np.median(l_channel[clean_skin_mask > 0] if np.any(clean_skin_mask) else l_channel))
        heat = cv2.normalize(np.abs(texture) * 0.45 + pig * 0.55 + (b_channel.astype(np.float32) - 128) * 0.2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mask = ((heat > 178) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": "heuristic_texture_pigmentation_analysis",
            "method": "lab_hsv_texture_pigmentation_pattern_analysis",
            "label": "AI-estimated UV-damage-like visual indicators",
            "confidence": round(min(1.0, area_ratio(mask, clean_skin_mask) * 5.0), 4),
            "affected_area_ratio": round(area_ratio(mask, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(mask, regions),
            "heatmap_url": write_heatmap_artifact(scan_dir, "uv_damage_visual_heatmap", heat),
        }
