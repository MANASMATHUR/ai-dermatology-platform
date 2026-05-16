from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact
from backend.app.ai.models.detection.yolo_acne_detector import YOLOAcneDetector
from backend.app.ai.models.segmentation.acne_refinement_unet import AcneRefinementUNet


class AcneAnalysis:
    def __init__(self) -> None:
        self.detector = YOLOAcneDetector()
        self.refiner = AcneRefinementUNet()

    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        det = self.detector.predict(image_bgr)
        ref = self.refiner.refine(image_bgr, det.get("detections", []))
        mask = ref["mask"]
        mask = ((mask > 0) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        return {
            "status": det["status"],
            "method": "yolov8n_detection_unet_refinement",
            "label": "AI-estimated acne-like visual indicators",
            "detections": det.get("detections", []),
            "lesion_like_count": len(det.get("detections", [])),
            "confidence": det.get("confidence"),
            "model_status": det,
            "refinement_status": {k: v for k, v in ref.items() if k != "mask"},
            "mask_url": write_mask_artifact(scan_dir, "acne_mask", mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "acne_heatmap", mask),
            "regions": {},
        }
