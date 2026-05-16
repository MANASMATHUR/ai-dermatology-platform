"""Aging / fine-line visual proxies via ridge emphasis (OpenCV)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task
from backend.app.ai.inference.onnx_runner import ONNXSession
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("aging")


def run_aging_analysis(image_bgr: np.ndarray, face_bbox: list[int] | None, scan_dir: Path) -> dict[str, Any]:
    resolved = resolve_for_task("aging_analysis")
    if resolved.runtime == "onnx" and resolved.path is not None:
        sess = ONNXSession(resolved.path)
        if sess.session is not None:
            return {
                "status": "partial",
                "method": "onnx_stub",
                "model_status": "onnx_loaded",
                "note": "ONNX IO wiring pending — classical fallback values returned.",
            }
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if face_bbox and len(face_bbox) == 4:
        x1, y1, x2, y2 = map(int, face_bbox)
        gray = gray[y1:y2, x1:x2]
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    detail = cv2.subtract(gray, blur)
    ridge = cv2.normalize(detail, None, 0, 255, cv2.NORM_MINMAX)
    from backend.app.ai.visualization.overlay_writer import write_overlay_png

    overlay = cv2.applyColorMap(ridge, cv2.COLORMAP_BONE)
    full_overlay = np.zeros_like(image_bgr)
    if face_bbox and len(face_bbox) == 4:
        x1, y1, x2, y2 = map(int, face_bbox)
        oh, ow = overlay.shape[:2]
        full_overlay[y1 : y1 + oh, x1 : x1 + ow] = overlay
    else:
        full_overlay = cv2.resize(overlay, (image_bgr.shape[1], image_bgr.shape[0]))
    op = write_overlay_png(scan_dir / "aging_overlay.png", image_bgr, full_overlay, alpha=0.35)
    score = int(max(0, min(100, round(float(np.mean(ridge)) * 0.35))))
    return {
        "status": "partial",
        "method": "classical_cv_fallback",
        "model_status": "model_not_loaded",
        "fine_line_proxy_0_100": score,
        "skin_smoothness_0_100": int(max(0, min(100, 100 - score))),
        "overlay_path": op,
    }
