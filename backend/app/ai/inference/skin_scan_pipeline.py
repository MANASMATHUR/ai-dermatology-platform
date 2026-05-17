from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.face_detector import SmartFaceDetector
from backend.app.ai.inference.skin_type_classifier import SkinTypeClassifier


@dataclass
class SkinScanResult:
    quality: dict[str, Any]
    face: dict[str, Any]
    acne: dict[str, Any]
    pigmentation: dict[str, Any]
    aging: dict[str, Any]
    skin_type: dict[str, Any]
    safety: dict[str, Any]
    disclaimer: str


class SkinScanPipeline:
    """
    MVP AI pipeline for GlowUp skin analysis.

    Important:
    - This pipeline does not provide medical diagnosis.
    - All results are AI-estimated visual indicators only.
    - Face detection uses SmartFaceDetector to reduce background false positives.
    """

    def __init__(self) -> None:
        self.face_detector = SmartFaceDetector()

        try:
            self.skin_type_classifier = SkinTypeClassifier()
        except Exception as exc:
            self.skin_type_classifier = None
            print(f"[WARN] Skin type classifier not loaded: {exc}")

    def analyze(self, image: np.ndarray, scan_id: str | None = None) -> dict[str, Any]:
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Invalid image input")

        quality = self._check_quality(image)
        face = self._detect_face(image)

        if not face["face_detected"]:
            return {
                "scan_id": scan_id,
                "status": "failed",
                "reason": "No clear face detected",
                "quality": quality,
                "face": face,
                "disclaimer": (
                    "This report contains AI-estimated visual indicators only. "
                    "It is not a medical diagnosis."
                ),
            }

        if face.get("multi_face"):
            return {
                "scan_id": scan_id,
                "status": "quality_rejected",
                "success": False,
                "rejection_type": "image_quality",
                "reason_codes": ["multiple_faces"],
                "message": "Multiple real face candidates were detected. Please upload one clear front-facing face.",
                "quality": quality,
                "face": face,
                "disclaimer": (
                    "AI-estimated visual indicators — not a clinical or medical diagnosis."
                ),
            }

        skin_mask = self._estimate_skin_mask(image, face_bbox=face.get("bbox"))

        acne = self._analyze_acne_placeholder(image, skin_mask)
        pigmentation = self._analyze_pigmentation_classical(image, skin_mask)
        aging = self._analyze_aging_placeholder(image, skin_mask)
        skin_type = self._estimate_skin_type(image, skin_mask)
        safety = self._safety_guardrail_placeholder(image, skin_mask)

        return {
            "scan_id": scan_id,
            "status": "success",
            "success": True,
            "quality": quality,
            "face": face,
            "acne": acne,
            "pigmentation": pigmentation,
            "aging": aging,
            "skin_type": skin_type,
            "safety": safety,
            "disclaimer": (
                "This report contains AI-estimated visual indicators only. "
                "It is not a medical diagnosis."
            ),
        }

    def _check_quality(self, image: np.ndarray) -> dict[str, Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur_score_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))

        blur_0_100 = min(100.0, blur_score_raw / 3.0)
        is_blurry = blur_score_raw < 80
        is_too_dark = brightness < 45
        is_too_bright = brightness > 225

        h, w = image.shape[:2]
        short_side = min(h, w)

        usable = (
            not is_blurry
            and not is_too_dark
            and not is_too_bright
            and short_side >= 384
        )

        reason_codes: list[str] = []
        warnings: list[str] = []

        if is_blurry:
            reason_codes.append("blurry")
        if is_too_dark:
            reason_codes.append("too_dark")
        if is_too_bright:
            reason_codes.append("too_bright")
        if short_side < 384:
            reason_codes.append("low_resolution")

        if brightness < 65 and not is_too_dark:
            warnings.append("slightly_dark")
        if brightness > 205 and not is_too_bright:
            warnings.append("slightly_bright")

        return {
            "level": "pass" if usable else "fail",
            "passed": usable,
            "reason_codes": reason_codes,
            "warnings": warnings,
            "scores": {
                "blur_raw": round(blur_score_raw, 2),
                "blur_0_100": round(blur_0_100, 2),
                "brightness_0_255": round(brightness, 2),
                "short_side": short_side,
                "width": w,
                "height": h,
            },
        }

    def _detect_face(self, image: np.ndarray) -> dict[str, Any]:
        """
        Smart face detection.

        Background false positives are filtered inside SmartFaceDetector.
        multi_face=True should only happen when multiple valid face candidates remain.
        """
        result = self.face_detector.detect(image)

        face_detected = result.get("bbox") is not None

        return {
            "face_detected": face_detected,
            "method": result.get("method", "smart_face_detector"),
            "bbox": result.get("bbox"),
            "confidence": result.get("confidence", 0.0),
            "multi_face": bool(result.get("multi_face", False)),
            "num_faces": int(result.get("num_faces", 0)),
            "side_face_likely": bool(result.get("side_face_likely", False)),
            "error": result.get("error"),
            "valid_candidates": result.get("valid_candidates", []),
            "debug": result.get("debug"),
        }

    def _estimate_skin_mask(
        self,
        image: np.ndarray,
        face_bbox: list[int] | None = None,
    ) -> np.ndarray:
        """
        Temporary classical skin mask.

        Uses YCrCb thresholding and limits the mask mostly to the detected face area.
        Later replace this with CelebAMask-HQ / face parsing segmentation model.
        """
        h, w = image.shape[:2]

        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)

        skin_mask = cv2.inRange(ycrcb, lower, upper)

        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox

            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.18)

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            face_region_mask = np.zeros((h, w), dtype=np.uint8)
            face_region_mask[y1:y2, x1:x2] = 255

            skin_mask = cv2.bitwise_and(skin_mask, face_region_mask)

        kernel = np.ones((5, 5), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)

        return skin_mask

    def _analyze_acne_placeholder(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Placeholder until ACNE04 YOLO acne detector is trained and integrated.
        """
        skin_area = int(np.sum(skin_mask > 0))

        return {
            "status": "model_not_loaded",
            "lesion_count": 0,
            "severity_score": None,
            "severity_label": None,
            "regions": {},
            "skin_area_pixels": skin_area,
            "message": "Acne detector training/integration pending.",
            "label": "AI-estimated acne-like visual indicators",
        }

    def _analyze_pigmentation_classical(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Classical CV pigmentation-like indicator estimation.

        This is not diagnosis. It estimates darker visual areas relative to detected skin.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]

        skin_pixels = l_channel[skin_mask > 0]

        if skin_pixels.size < 100:
            return {
                "status": "low_skin_area",
                "pigmentation_score": None,
                "dark_spot_area_percent": 0.0,
                "baseline_luminance": None,
                "label": "AI-estimated pigmentation-like visual indicators",
                "message": "Not enough detected skin area for pigmentation estimation.",
            }

        baseline = float(np.median(skin_pixels))
        threshold = max(10.0, baseline * 0.18)

        dark_mask = np.zeros_like(l_channel, dtype=np.uint8)
        dark_mask[(skin_mask > 0) & (l_channel < baseline - threshold)] = 255

        skin_area = max(int(np.sum(skin_mask > 0)), 1)
        affected_area = int(np.sum(dark_mask > 0))
        affected_percent = float((affected_area / skin_area) * 100.0)

        pigmentation_score = min(100.0, affected_percent * 12.0)

        return {
            "status": "classical_cv_estimate",
            "pigmentation_score": round(pigmentation_score, 2),
            "dark_spot_area_percent": round(affected_percent, 2),
            "baseline_luminance": round(baseline, 2),
            "threshold_used": round(threshold, 2),
            "label": "AI-estimated pigmentation-like visual indicators",
            "note": (
                "This estimate may be affected by lighting, shadows, makeup, "
                "camera white balance, facial hair, and image quality."
            ),
        }

    def _analyze_aging_placeholder(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Temporary classical fine-line / texture proxy.

        Replace later with wrinkle segmentation model.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        edges = cv2.Canny(enhanced, 60, 160)

        skin_area = max(int(np.sum(skin_mask > 0)), 1)
        edge_density = float(np.sum((edges > 0) & (skin_mask > 0)) / skin_area)

        fine_line_score = min(100.0, edge_density * 300.0)

        return {
            "status": "classical_cv_estimate",
            "fine_line_score": round(fine_line_score, 2),
            "edge_density": round(edge_density, 6),
            "label": "AI-estimated fine-line texture indicators",
            "note": (
                "This is a rough visual texture proxy. It may count pores, hair, "
                "shadows, or image noise as line-like texture."
            ),
        }

    def _estimate_skin_type(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Run trained skin type classifier.

        Returns AI-estimated cosmetic skin type indicators only.
        Not a medical diagnosis.
        """
        if self.skin_type_classifier is None:
            return {
                "status": "model_not_loaded",
                "skin_type_estimate": None,
                "confidence": 0.0,
                "probabilities": {},
                "message": "Skin type classifier model not available.",
                "label": "AI-estimated skin type visual indicator",
            }

        try:
            result = self.skin_type_classifier.predict(
                image_bgr=image,
                skin_mask=skin_mask,
            )

            return {
                "status": result.get("status", "success"),
                "skin_type_estimate": result.get("skin_type_estimate"),
                "confidence": result.get("confidence", 0.0),
                "probabilities": result.get("probabilities", {}),
                "label": "AI-estimated skin type visual indicator",
                "note": (
                    "This is an AI-estimated cosmetic skin type prediction based on image appearance. "
                    "It may be affected by lighting, makeup, camera quality, and skin preparation."
                ),
            }

        except Exception as exc:
            return {
                "status": "failed",
                "skin_type_estimate": None,
                "confidence": 0.0,
                "probabilities": {},
                "error": str(exc),
                "label": "AI-estimated skin type visual indicator",
            }

    def _safety_guardrail_placeholder(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
    ) -> dict[str, Any]:
        """
        Placeholder for future lesion/suspicious-pattern safety model.
        """
        return {
            "status": "not_enabled",
            "flags": [],
            "message": "Lesion safety model pending.",
            "label": "AI-estimated visual safety guardrail",
        }
