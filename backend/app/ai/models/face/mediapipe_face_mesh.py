"""MediaPipe Face Mesh wrapper."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.ai.face.landmark_detector import detect_landmarks


class MediaPipeFaceMesh:
    def landmarks(self, image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict[str, Any]:
        out = detect_landmarks(image_bgr, face_bbox)
        out.setdefault("method", "mediapipe_face_mesh")
        return out
