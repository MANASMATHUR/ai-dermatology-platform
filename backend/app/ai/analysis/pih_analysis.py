from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.analysis._cv import area_ratio, lab_channels, region_scores_from_mask
from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact
from backend.app.ai.models.detection.yolo_spot_detector import YOLOSpotDetector


class PIHAnalysis:
    def __init__(self) -> None:
        self.detector = YOLOSpotDetector()

    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        det = self.detector.predict(image_bgr)
        l_channel, _, b_channel = lab_channels(image_bgr)
        lab_mask = ((l_channel < np.percentile(l_channel[clean_skin_mask > 0], 35) if np.any(clean_skin_mask) else False) & (b_channel > np.percentile(b_channel, 55)) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        lab_mask = cv2.medianBlur(lab_mask, 5)
        return {
            "status": det["status"] if det["status"] == "success" else "heuristic_lab_hsv_analysis",
            "method": "yolov8n_spot_detector_lab_hsv_analysis",
            "label": "AI-estimated PIH-like mark visual indicators",
            "detections": det.get("detections", []),
            "confidence": det.get("confidence"),
            "model_status": det,
            "affected_area_ratio": round(area_ratio(lab_mask, clean_skin_mask), 4),
            "region_scores": region_scores_from_mask(lab_mask, regions),
            "mask_url": write_mask_artifact(scan_dir, "pih_like_mask", lab_mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "pih_like_heatmap", lab_mask),
            "_mask": lab_mask,
        }
