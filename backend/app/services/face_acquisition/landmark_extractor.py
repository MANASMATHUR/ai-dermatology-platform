"""landmark_extractor.py — MediaPipe FaceMesh landmark extraction."""
from __future__ import annotations
import logging
from typing import Any
import numpy as np

logger = logging.getLogger(__name__)


def extract_landmarks(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Extract 468 facial landmarks using MediaPipe FaceMesh.
    Returns normalized (x, y) coordinates and JSON-safe metadata.
    Fails gracefully if MediaPipe is unavailable.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "landmarks": None, "landmark_count": 0}

    try:
        import mediapipe as mp
        import cv2

        mp_face_mesh = mp.solutions.face_mesh
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as face_mesh:
            results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {"error": "no_face_detected", "landmarks": None, "landmark_count": 0}

        lm = results.multi_face_landmarks[0]
        landmarks = [(float(p.x), float(p.y)) for p in lm.landmark]

        return {
            "landmarks": landmarks,
            "landmark_count": len(landmarks),
        }
    except ImportError:
        return {"error": "mediapipe_not_installed", "landmarks": None, "landmark_count": 0}
    except Exception as exc:
        logger.exception("Landmark extraction failed")
        return {"error": str(exc), "landmarks": None, "landmark_count": 0}
