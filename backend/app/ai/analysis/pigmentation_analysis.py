from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, lab_channels, masked_values, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact
from backend.app.ai.inference.model_loader import resolve_for_task


class PigmentationAnalysis:
    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        l_channel, _, _ = lab_channels(image_bgr)
        skin_l = masked_values(l_channel, clean_skin_mask)
        resolved = resolve_for_task("pigmentation_segmentation")
        if skin_l.size < 100:
            mask = np.zeros_like(clean_skin_mask)
            status = "insufficient_skin_area"
            confidence = None
        else:
            baseline = float(np.median(skin_l))
            delta = np.clip(baseline - l_channel.astype(np.float32), 0, 80)
            threshold = max(12.0, float(np.std(skin_l)) * 1.35)
            mask = (((delta > threshold) & (clean_skin_mask > 0)).astype(np.uint8) * 255)
            mask = cv2.medianBlur(mask, 5)
            status = "heuristic_lab_analysis" if resolved.runtime == "none" else "model_pending_heuristic_lab_analysis"
            confidence = round(min(1.0, max(0.0, area_ratio(mask, clean_skin_mask) * 6.0)), 4)
        return {
            "status": status,
            "method": "unet_segmentation_lab_color_analysis",
            "label": "AI-estimated pigmentation-like visual indicators",
            "confidence": confidence,
            "model_status": {
                "status": "model_not_available" if resolved.runtime == "none" else "model_configured",
                "model_name": "U-Net pigmentation segmentation",
                "missing_weight_path": resolved.config.get("onnx_path") or resolved.config.get("weights_path"),
            },
            "affected_area_ratio": round(area_ratio(mask, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(mask, regions),
            "mask_url": write_mask_artifact(scan_dir, "pigmentation_mask", mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "pigmentation_heatmap", mask),
            "_mask": mask,
        }
