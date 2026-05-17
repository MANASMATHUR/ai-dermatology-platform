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
        l_star = L * 100.0 / 255.0
        b_star = b - 128.0
        ita = float(np.degrees(np.arctan2(l_star - 50.0, max(abs(b_star), 0.001))))
        if L > 205:
            fitz = "I-II"
            monk = 2
        elif L > 175:
            fitz = "II-III"
            monk = 3
        elif L > 145:
            fitz = "III-IV"
            monk = 5
        elif L > 115:
            fitz = "IV-V"
            monk = 7
        else:
            fitz = "V-VI"
            monk = 9
        undertone = "warm" if b - a > 8 else "cool" if a - b > 4 else "neutral"
        return {
            "status": "calibrated_color_estimate",
            "method": "lab_ycbcr_calibrated_classifier",
            "label": "AI-estimated skin tone/Fitzpatrick visual indicators",
            "ita": round(ita, 2),
            "monk_tone_estimate": monk,
            "fitzpatrick_estimate": fitz,
            "undertone": undertone,
            "confidence": round(min(1.0, max(0.25, np.sum(clean_skin_mask > 0) / clean_skin_mask.size * 2.0)), 4),
            "features": {"lab_median": [round(L, 2), round(a, 2), round(b, 2)], "y_median": round(y, 2)},
            "summary": f"Estimated skin tone from clean skin pixels: Fitzpatrick range {fitz}, Monk tone about {monk}, {undertone} undertone.",
        }
