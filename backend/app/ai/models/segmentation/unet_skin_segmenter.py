"""U-Net skin segmentation wrapper with documented classical fallback."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task
from backend.app.ai.inference.onnx_runner import ONNXSession
from backend.app.ai.segmentation.skin_segmenter import classical_skin_mask


class UNetSkinSegmenter:
    task_key = "skin_segmentation"
    model_name = "U-Net skin segmentation"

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

    def segment(self, image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict[str, Any]:
        session = self._load()
        resolved = getattr(self, "_resolved", resolve_for_task(self.task_key))
        if session is not None and session.session is not None:
            # Generic ONNX segmentation IO: NCHW float32 BGR->RGB, output first tensor.
            h, w = image_bgr.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(image_bgr, (256, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]
            name = session.session.get_inputs()[0].name
            out = session.run(None, {name: inp})
            if out:
                pred = np.asarray(out[0])
                pred = np.squeeze(pred)
                if pred.ndim == 3:
                    pred = pred[0]
                mask = cv2.resize((pred > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
                return {
                    "status": "success",
                    "model_status": "loaded",
                    "model_name": self.model_name,
                    "method": "unet_onnx",
                    "mask": mask,
                    "confidence": float(np.mean(pred[pred > 0.5])) if np.any(pred > 0.5) else 0.0,
                }
        fallback = classical_skin_mask(image_bgr, face_bbox)
        return {
            "status": "heuristic_fallback",
            "model_status": "model_not_available",
            "model_name": self.model_name,
            "missing_weight_path": resolved.config.get("onnx_path") or resolved.config.get("weights_path"),
            "method": "ycrcb_hsv_skin_threshold",
            "mask": fallback["mask"],
            "confidence": fallback.get("confidence"),
            "skin_coverage_ratio": fallback.get("skin_coverage_ratio"),
        }
