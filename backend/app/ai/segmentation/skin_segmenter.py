"""Skin mask — ONNX/U-Net if present else HSV + YCrCb classical fallback."""
from __future__ import annotations

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task
from backend.app.ai.inference.onnx_runner import ONNXSession
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("skin_segmenter")


def segment_skin(image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict:
    resolved = resolve_for_task("skin_segmentation")
    if resolved.runtime == "onnx" and resolved.path is not None:
        sess = ONNXSession(resolved.path)
        if sess.session is not None:
            return {
                "model_status": "onnx_loaded",
                "segmentation_method": "onnx",
                "mask": None,
                "confidence": None,
                "note": "ONNX graph IO not wired — use classical fallback until export matches.",
            }
    return classical_skin_mask(image_bgr, face_bbox)


def classical_skin_mask(image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)

    lower_hsv = np.array([0, 35, 35], dtype=np.uint8)
    upper_hsv = np.array([35, 255, 255], dtype=np.uint8)
    mask_h = cv2.inRange(hsv, lower_hsv, upper_hsv)

    lower_yc = np.array([0, 135, 85], dtype=np.uint8)
    upper_yc = np.array([255, 180, 135], dtype=np.uint8)
    mask_y = cv2.inRange(ycrcb, lower_yc, upper_yc)

    mask = cv2.bitwise_and(mask_h, mask_y)
    mask = cv2.medianBlur(mask, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    if face_bbox and len(face_bbox) == 4:
        x1, y1, x2, y2 = map(int, face_bbox)
        roi = np.zeros_like(mask)
        roi[y1:y2, x1:x2] = 255
        mask = cv2.bitwise_and(mask, roi)

    coverage = float(np.mean(mask > 0))
    conf = float(max(0.0, min(1.0, coverage * 2.5)))
    return {
        "model_status": "model_not_loaded",
        "segmentation_method": "classical_cv_fallback",
        "mask": mask,
        "confidence": round(conf, 4),
        "skin_coverage_ratio": round(coverage, 4),
    }
