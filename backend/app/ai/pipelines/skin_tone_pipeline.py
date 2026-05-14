"""Fitzpatrick-like visual category from LAB (thresholds relaxed for darker skin)."""
from __future__ import annotations

import cv2
import numpy as np


def run_skin_tone_analysis(image_bgr: np.ndarray, face_bbox: list[int] | None) -> dict:
    roi = image_bgr
    if face_bbox and len(face_bbox) == 4:
        x1, y1, x2, y2 = map(int, face_bbox)
        roi = image_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return {"status": "failed", "model_status": "model_not_loaded", "method": "classical_cv_fallback", "error": "no_roi"}
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L = float(np.median(lab[:, :, 0]))
    a = float(np.median(lab[:, :, 1])) - 128.0
    b = float(np.median(lab[:, :, 2])) - 128.0
    # Wider bands — darker skin often lower L with healthy chroma
    if L < 48:
        fitz = "V"
    elif L < 72:
        fitz = "IV"
    elif L < 100:
        fitz = "III"
    elif L < 130:
        fitz = "II"
    else:
        fitz = "I"
    undertone = "warm" if b > a + 3 else "cool" if a > b + 3 else "neutral"
    conf = float(max(0.25, min(0.95, 1.0 - abs(L - 90) / 200.0)))
    return {
        "status": "partial",
        "method": "classical_cv_fallback",
        "model_status": "model_not_loaded",
        "fitzpatrick_visual_category": fitz,
        "undertone_visual_guess": undertone,
        "confidence": round(conf, 3),
        "explanation": "AI-estimated visual tone from median L* under face ROI — not a clinical typing.",
        "lab_medians": {"L": round(L, 2), "a_star_offset": round(a, 2), "b_star_offset": round(b, 2)},
    }
