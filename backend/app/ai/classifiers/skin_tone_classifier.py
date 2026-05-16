"""LAB + YCbCr calibrated Fitzpatrick/undertone estimator."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class SkinToneClassifier:
    def predict(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray) -> dict[str, Any]:
        if not np.any(clean_skin_mask):
            return {"status": "insufficient_skin_area", "confidence": None, "fitzpatrick_estimate": None, "undertone": None}
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        ycc = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        L = float(np.median(lab[:, :, 0][clean_skin_mask > 0]))
        a = float(np.median(lab[:, :, 1][clean_skin_mask > 0]))
        b = float(np.median(lab[:, :, 2][clean_skin_mask > 0]))
        y = float(np.median(ycc[:, :, 0][clean_skin_mask > 0]))
        if L > 205:
            fitz = "I-II"
        elif L > 175:
            fitz = "II-III"
        elif L > 145:
            fitz = "III-IV"
        elif L > 115:
            fitz = "IV-V"
        else:
            fitz = "V-VI"
        undertone = "warm" if b - a > 8 else "cool" if a - b > 4 else "neutral"
        return {
            "status": "calibrated_color_estimate",
            "method": "lab_ycbcr_calibrated_classifier",
            "label": "AI-estimated skin tone/Fitzpatrick visual indicators",
            "fitzpatrick_estimate": fitz,
            "undertone": undertone,
            "confidence": round(min(1.0, max(0.25, np.sum(clean_skin_mask > 0) / clean_skin_mask.size * 2.0)), 4),
            "features": {"lab_median": [round(L, 2), round(a, 2), round(b, 2)], "y_median": round(y, 2)},
        }
