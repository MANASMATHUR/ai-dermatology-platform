"""468 landmarks via MediaPipe Face Mesh when available."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("landmarks")


def detect_landmarks(image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict[str, Any]:
    if image_bgr is None or image_bgr.size == 0 or face_bbox is None:
        return {"available": False, "landmarks_norm": None, "error": "no_input"}
    try:
        import mediapipe as mp

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_bgr.shape[:2]
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as mesh:
            res = mesh.process(rgb)
        if not res.multi_face_landmarks:
            return {"available": False, "landmarks_norm": None, "error": "no_landmarks"}
        lm = res.multi_face_landmarks[0].landmark
        pts = [[float(p.x), float(p.y), float(p.z)] for p in lm]
        return {"available": True, "landmarks_norm": pts, "image_width": w, "image_height": h}
    except ImportError:
        logger.info("mediapipe_face_mesh_unavailable")
        return {"available": False, "landmarks_norm": None, "error": "mediapipe_missing"}
    except Exception:
        logger.warning("landmark_detection_failed")
        return {"available": False, "landmarks_norm": None, "error": "failed"}
