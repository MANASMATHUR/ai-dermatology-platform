"""face_detector.py — Lightweight face detection wrapper for face_acquisition pipeline."""
from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _bbox_area(det: Any, w: int, h: int) -> tuple[list[int], float]:
    bb = det.location_data.relative_bounding_box
    x1 = max(0, int(bb.xmin * w))
    y1 = max(0, int(bb.ymin * h))
    x2 = min(w, int((bb.xmin + bb.width) * w))
    y2 = min(h, int((bb.ymin + bb.height) * h))
    area = float(max(0, x2 - x1) * max(0, y2 - y1))
    return [x1, y1, x2, y2], area


def detect_face_bbox(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Detect face bounding boxes using MediaPipe Face Detection when available.
    Falls back to OpenCV Haar cascade. Returns JSON-safe dict including
    ``num_faces``, ``multi_face``, and heuristics for side-profile / covering.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_image", "bbox": None, "confidence": None, "num_faces": 0}

    try:
        import mediapipe as mp

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_bgr.shape[:2]

        with mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        ) as detector:
            results = detector.process(rgb)

        dets = results.detections or []
        if not dets:
            return {"error": "no_face_detected", "bbox": None, "confidence": None, "num_faces": 0}

        scored: list[tuple[list[int], float, float]] = []
        for det in dets:
            bbox, area = _bbox_area(det, w, h)
            conf = float(det.score[0]) if det.score is not None else 0.0
            scored.append((bbox, area, conf))
        scored.sort(key=lambda t: t[1], reverse=True)
        best_bbox, best_area, best_conf = scored[0]
        x1, y1, x2, y2 = best_bbox
        fw = max(1, x2 - x1)
        fh = max(1, y2 - y1)
        aspect = fw / fh
        side_face_likely = aspect < 0.52

        out: dict[str, Any] = {
            "bbox": best_bbox,
            "confidence": round(best_conf, 4),
            "face_width_px": fw,
            "face_height_px": fh,
            "num_faces": len(dets),
            "multi_face": len(dets) > 1,
            "side_face_likely": side_face_likely,
            "backend": "mediapipe",
        }
        return out
    except ImportError:
        return _haar_fallback(image_bgr)
    except Exception:
        logger.exception("Face detection failed")
        return {"error": "face_detection_failed", "bbox": None, "confidence": None, "num_faces": 0}


def _haar_fallback(image_bgr: np.ndarray) -> dict[str, Any]:
    """OpenCV Haar cascade fallback."""
    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return {"error": "no_face_detected", "bbox": None, "confidence": None, "num_faces": 0, "backend": "haar"}
        multi = len(faces) > 1
        areas = [(int(x), int(y), int(x + fw), int(y + fh), float(fw * fh)) for (x, y, fw, fh) in faces]
        areas.sort(key=lambda t: t[4], reverse=True)
        x, y, x2, y2, _ = areas[0]
        fw = x2 - x
        fh = y2 - y
        aspect = fw / max(1, fh)
        return {
            "bbox": [x, y, x2, y2],
            "confidence": None,
            "face_width_px": fw,
            "face_height_px": fh,
            "num_faces": len(faces),
            "multi_face": multi,
            "side_face_likely": aspect < 0.52,
            "backend": "haar",
        }
    except Exception:
        return {"error": "face_detection_failed", "bbox": None, "confidence": None, "num_faces": 0}
