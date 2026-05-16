"""YOLOv8n acne detector wrapper. Missing weights produce controlled status."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.ai.inference.model_loader import pick_device, resolve_for_task, try_load_yolo


class YOLOAcneDetector:
    task_key = "acne_detection"
    model_name = "YOLOv8n acne detection"

    def __init__(self) -> None:
        self._model = None
        self._loaded = False

    def _load(self):
        if not self._loaded:
            resolved = resolve_for_task(self.task_key)
            self._resolved = resolved
            self._model = try_load_yolo(resolved) if resolved.runtime == "pytorch" else None
            self._loaded = True
        return self._model

    def predict(self, image_bgr: np.ndarray) -> dict[str, Any]:
        model = self._load()
        resolved = getattr(self, "_resolved", resolve_for_task(self.task_key))
        if model is None:
            configured = resolved.config.get("weights_path") or resolved.config.get("onnx_path")
            return {
                "status": "model_not_available",
                "model_name": self.model_name,
                "missing_weight_path": configured,
                "detections": [],
                "confidence": None,
            }
        results = model.predict(source=image_bgr, device=str(pick_device()), verbose=False)
        detections: list[dict[str, Any]] = []
        for result in results:
            if result.boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            for box in result.boxes:
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0]) if box.conf is not None else None
                cls = int(box.cls[0]) if box.cls is not None else -1
                detections.append(
                    {"bbox_xyxy": xyxy, "confidence": conf, "class_id": cls, "label": names.get(cls, str(cls))}
                )
        max_conf = max((float(d["confidence"]) for d in detections if d.get("confidence") is not None), default=None)
        return {"status": "success", "model_name": self.model_name, "detections": detections, "confidence": max_conf}
