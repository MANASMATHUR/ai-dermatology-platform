"""MediaPipe Face Detection wrapper with OpenCV fallback only for availability."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.ai.inference.face_detector import SmartFaceDetector


class MediaPipeFaceDetector:
    """Lazy MediaPipe face detector used by the production skin scan pipeline."""

    def __init__(self) -> None:
        self._detector: SmartFaceDetector | None = None

    def _load(self) -> SmartFaceDetector:
        if self._detector is None:
            self._detector = SmartFaceDetector()
        return self._detector

    def detect(self, image_bgr: np.ndarray) -> dict[str, Any]:
        result = self._load().detect(image_bgr)
        return {
            "face_detected": result.get("bbox") is not None,
            "method": result.get("method"),
            "bbox": result.get("bbox"),
            "confidence": result.get("confidence"),
            "multi_face": bool(result.get("multi_face")),
            "num_faces": int(result.get("num_faces") or 0),
            "side_face_likely": bool(result.get("side_face_likely")),
            "error": result.get("error"),
            "valid_candidates": result.get("valid_candidates", []),
            "debug": result.get("debug"),
        }
