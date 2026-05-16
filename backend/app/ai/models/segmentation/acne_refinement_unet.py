"""U-Net acne mask refinement wrapper."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task


class AcneRefinementUNet:
    task_key = "acne_refinement"

    def refine(self, image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> dict[str, Any]:
        h, w = image_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        resolved = resolve_for_task(self.task_key)
        for det in detections:
            bbox = det.get("bbox_xyxy")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.ellipse(mask, ((x1 + x2) // 2, (y1 + y2) // 2), (max(2, (x2 - x1) // 2), max(2, (y2 - y1) // 2)), 0, 0, 360, 255, -1)
        return {
            "status": "model_not_available" if resolved.runtime == "none" else "heuristic_refinement",
            "missing_weight_path": resolved.config.get("onnx_path") or resolved.config.get("weights_path"),
            "mask": mask,
            "confidence": None,
        }
