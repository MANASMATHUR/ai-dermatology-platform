"""Image quality gate: pass / warning / fail (tone-aware for darker skin)."""
from __future__ import annotations

import cv2
import numpy as np

from backend.app.ai.config.ai_settings import get_ai_settings
from backend.app.ai.face.face_detector import LOW_FACE_CONFIDENCE_THRESHOLD, detect_face_bbox
from backend.app.ai.quality.lighting_quality import lighting_metrics


def evaluate_image_quality(image_bgr: np.ndarray, face_detection: dict | None = None) -> dict:
    s = get_ai_settings()
    if image_bgr is None or image_bgr.size == 0:
        return {"level": "fail", "passed": False, "reason_codes": ["empty_image"], "scores": {}}

    h, w = image_bgr.shape[:2]
    short_side = min(h, w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blur_score = int(max(0, min(100, round(10.0 * (max(0.0, lap_var) ** 0.45)))))

    lit = lighting_metrics(gray)
    if face_detection is None:
        face_detection = detect_face_bbox(image_bgr)
    bbox = face_detection.get("bbox")
    multi = bool(face_detection.get("multi_face"))
    side = bool(face_detection.get("side_face_likely"))
    face_conf = float(face_detection.get("confidence") or 0.0)
    face_method = face_detection.get("method")
    face_err = face_detection.get("error")

    reason_codes: list[str] = []
    if short_side < s.MIN_SHORT_SIDE:
        reason_codes.append("resolution_too_low")
    if max(h, w) > s.MAX_IMAGE_SIDE:
        reason_codes.append("resolution_too_large")
    if short_side >= s.FACE_REQUIRED_SHORT_SIDE:
        if bbox is None:
            reason_codes.append("face_not_visible")
        if multi:
            reason_codes.append("multiple_faces")
        if side and bbox is not None:
            reason_codes.append("side_face")
        if bbox is not None and face_conf < LOW_FACE_CONFIDENCE_THRESHOLD:
            reason_codes.append("low_face_confidence")
    if blur_score < 8 and short_side >= s.FACE_REQUIRED_SHORT_SIDE:
        reason_codes.append("extreme_blur")
    if lit.get("too_dark"):
        reason_codes.append("too_dark")
    if lit.get("overexposed"):
        reason_codes.append("overexposed")

    hard = {
        "resolution_too_low",
        "resolution_too_large",
        "face_not_visible",
        "multiple_faces",
        "side_face",
        "extreme_blur",
        "empty_image",
    }
    soft = {"too_dark", "overexposed", "low_face_confidence"}

    has_hard = bool(set(reason_codes) & hard)
    has_soft = bool(set(reason_codes) & soft)

    if has_hard:
        level = "fail"
    elif has_soft:
        level = "warning"
    else:
        level = "pass"

    return {
        "level": level,
        "passed": level != "fail",
        "reason_codes": reason_codes,
        "scores": {
            "blur_0_100": blur_score,
            "lighting": lit,
            "short_side": int(short_side),
            "width": int(w),
            "height": int(h),
        },
        "face": {
            "bbox": bbox,
            "multi_face": multi,
            "side_face_likely": side,
            "confidence": face_conf,
            "method": face_method,
            "error": face_err,
            "debug": face_detection.get("debug"),
        },
    }
