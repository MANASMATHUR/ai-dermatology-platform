"""face_detector.py — Lightweight face detection wrapper for face_acquisition pipeline."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_face_bbox(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Detect a single face bounding box using MediaPipe Face Detection.
    Falls back to OpenCV Haar cascade if MediaPipe is unavailable.
    Returns JSON-safe dict.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "bbox": None, "confidence": None}

    try:
        import mediapipe as mp
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_bgr.shape[:2]

        with mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        ) as detector:
            results = detector.process(rgb)

        if not results.detections:
            return {"error": "no_face_detected", "bbox": None, "confidence": None}

        det = results.detections[0]
        bb = det.location_data.relative_bounding_box
        x1 = max(0, int(bb.xmin * w))
        y1 = max(0, int(bb.ymin * h))
        x2 = min(w, int((bb.xmin + bb.width) * w))
        y2 = min(h, int((bb.ymin + bb.height) * h))

        return {
            "bbox": [x1, y1, x2, y2],
            "confidence": round(float(det.score[0]), 4),
            "face_width_px": x2 - x1,
            "face_height_px": y2 - y1,
        }
    except ImportError:
        return _haar_fallback(image_bgr)
    except Exception as exc:
        logger.exception("Face detection failed")
        return {"error": str(exc), "bbox": None, "confidence": None}


def _haar_fallback(image_bgr: np.ndarray) -> dict[str, Any]:
    """OpenCV Haar cascade fallback."""
    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return {"error": "no_face_detected", "bbox": None, "confidence": None, "backend": "haar"}
        x, y, fw, fh = faces[0]
        return {"bbox": [int(x), int(y), int(x + fw), int(y + fh)], "confidence": None, "backend": "haar"}
    except Exception as exc:
        return {"error": str(exc), "bbox": None, "confidence": None}
