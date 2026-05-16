from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, lab_channels, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact


class MelasmaAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        l_channel, _, b_channel = lab_channels(image_bgr)
        h, w = l_channel.shape
        dark = ((l_channel < np.percentile(l_channel[clean_skin_mask > 0], 38) if np.any(clean_skin_mask) else False) & (b_channel > np.percentile(b_channel, 55)) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        mirrored = cv2.flip(dark, 1)
        symmetry_overlap = float(np.sum((dark > 0) & (mirrored > 0)) / max(int(np.sum(dark > 0)), 1))
        mask = dark if symmetry_overlap >= 0.18 else np.zeros((h, w), dtype=np.uint8)
        return {
            "status": "rule_based_estimate",
            "method": "symmetry_lab_patch_analysis",
            "label": "AI-estimated melasma-like visual pattern indicators",
            "confidence": round(min(1.0, symmetry_overlap), 4),
            "symmetry_overlap": round(symmetry_overlap, 4),
            "affected_area_ratio": round(area_ratio(mask, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(mask, regions),
            "mask_url": write_mask_artifact(scan_dir, "melasma_like_patch_mask", mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "melasma_like_heatmap", mask),
            "_mask": mask,
        }
