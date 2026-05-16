"""BiSeNet face parsing wrapper with safe unavailable status."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task
from backend.app.ai.inference.onnx_runner import ONNXSession


class BiSeNetFaceParser:
    task_key = "face_parsing"
    model_name = "BiSeNet face parsing"

    def __init__(self) -> None:
        self._session: ONNXSession | None = None
        self._loaded = False

    def _load(self) -> ONNXSession | None:
        if not self._loaded:
            resolved = resolve_for_task(self.task_key)
            self._resolved = resolved
            self._session = ONNXSession(resolved.path) if resolved.runtime == "onnx" and resolved.path else None
            self._loaded = True
        return self._session

    def parse(self, image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict[str, Any]:
        session = self._load()
        resolved = getattr(self, "_resolved", resolve_for_task(self.task_key))
        h, w = image_bgr.shape[:2]
        if session is not None and session.session is not None:
            rgb = cv2.cvtColor(cv2.resize(image_bgr, (512, 512)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]
            name = session.session.get_inputs()[0].name
            out = session.run(None, {name: inp})
            if out:
                labels = np.squeeze(np.asarray(out[0]))
                if labels.ndim == 3:
                    labels = np.argmax(labels, axis=0)
                labels = cv2.resize(labels.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                face_mask = (labels > 0).astype(np.uint8) * 255
                return {"status": "success", "model_status": "loaded", "labels": labels, "face_mask": face_mask}
        mask = np.zeros((h, w), dtype=np.uint8)
        if face_bbox and len(face_bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in face_bbox]
            cv2.ellipse(mask, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, int((y2 - y1) * 0.58)), 0, 0, 360, 255, -1)
        return {
            "status": "model_not_available",
            "model_status": "model_not_available",
            "model_name": self.model_name,
            "missing_weight_path": resolved.config.get("onnx_path") or resolved.config.get("weights_path"),
            "labels": None,
            "face_mask": mask,
        }
