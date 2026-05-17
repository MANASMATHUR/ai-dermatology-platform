from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    bbox: list[int] | None
    confidence: float
    method: str
    multi_face: bool
    num_faces: int
    side_face_likely: bool
    error: str | None
    candidates: list[dict[str, Any]]


class SmartFaceDetector:
    """
    Smart face detector for GlowUp.

    Goal:
    - Ignore background false positives
    - Use MediaPipe if installed
    - Fall back to OpenCV Haar
    - Only report multiple_faces=True when multiple real face candidates remain
    """

    def __init__(
        self,
        min_face_area_ratio: float = 0.035,
        max_face_area_ratio: float = 0.75,
        min_confidence: float = 0.45,
    ) -> None:
        self.min_face_area_ratio = min_face_area_ratio
        self.max_face_area_ratio = max_face_area_ratio
        self.min_confidence = min_confidence

        self.mp_face_detection = None
        self.mp_available = False

        try:
            import mediapipe as mp  # type: ignore

            self.mp_face_detection = mp.solutions.face_detection
            self.mp_available = True
        except Exception:
            self.mp_available = False

        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        self.haar = cv2.CascadeClassifier(
            haar_dir + "haarcascade_frontalface_default.xml"
        ) if haar_dir else cv2.CascadeClassifier()

    def detect(self, image_bgr: np.ndarray) -> dict[str, Any]:
        if image_bgr is None or not isinstance(image_bgr, np.ndarray):
            return self._empty("invalid_image")

        h, w = image_bgr.shape[:2]

        candidates: list[dict[str, Any]] = []

        if self.mp_available:
            candidates = self._detect_mediapipe(image_bgr)

        if not candidates:
            candidates = self._detect_haar(image_bgr)

        valid_candidates = self._filter_candidates(
            candidates=candidates,
            image_width=w,
            image_height=h,
        )

        if not valid_candidates:
            return {
                "bbox": None,
                "confidence": 0.0,
                "method": "smart_face_detector",
                "multi_face": False,
                "num_faces": 0,
                "side_face_likely": False,
                "error": "no_valid_face",
                "candidates": candidates,
                "valid_candidates": [],
                "debug": self._debug_payload(
                    raw_count=len(candidates),
                    filtered_count=0,
                    primary_bbox=None,
                    secondary_bboxes=[],
                    reason="all_detections_filtered",
                ),
            }

        valid_candidates = sorted(
            valid_candidates,
            key=lambda x: x["score"],
            reverse=True,
        )

        primary = valid_candidates[0]
        secondary_candidates = self._secondary_face_candidates(primary, valid_candidates[1:])
        multi_face = len(secondary_candidates) > 0
        warnings = []
        if len(candidates) > 1 and not multi_face:
            warnings.append("possible_extra_face_ignored")
        reason = "strong_separate_secondary_faces" if multi_face else "single_primary_after_filtering"

        return {
            "bbox": primary["bbox"],
            "confidence": round(float(primary["confidence"]), 4),
            "method": primary["method"],
            "multi_face": multi_face,
            "num_faces": 1 + len(secondary_candidates),
            "side_face_likely": self._side_face_likely(primary["bbox"]),
            "error": None,
            "candidates": candidates,
            "valid_candidates": [primary, *secondary_candidates],
            "debug": self._debug_payload(
                raw_count=len(candidates),
                filtered_count=1 + len(secondary_candidates),
                primary_bbox=primary["bbox"],
                secondary_bboxes=[c["bbox"] for c in secondary_candidates],
                reason=reason,
                warnings=warnings,
            ),
        }

    def _detect_mediapipe(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_bgr.shape[:2]

        detections: list[dict[str, Any]] = []

        if self.mp_face_detection is None:
            return detections

        with self.mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.45,
        ) as detector:
            result = detector.process(image_rgb)

            if not result.detections:
                return detections

            for det in result.detections:
                score = float(det.score[0]) if det.score else 0.0
                box = det.location_data.relative_bounding_box

                x1 = int(box.xmin * w)
                y1 = int(box.ymin * h)
                bw = int(box.width * w)
                bh = int(box.height * h)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x1 + bw)
                y2 = min(h, y1 + bh)

                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": score,
                        "method": "mediapipe_face_detection",
                    }
                )

        return detections

    def _detect_haar(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        h, w = image_bgr.shape[:2]
        min_size = max(80, int(min(h, w) * 0.12))
        if self.haar.empty():
            return []

        faces = self.haar.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=7,
            minSize=(min_size, min_size),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        detections: list[dict[str, Any]] = []

        for x, y, fw, fh in faces:
            x1 = int(x)
            y1 = int(y)
            x2 = int(x + fw)
            y2 = int(y + fh)

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": 0.55,
                    "method": "opencv_haar",
                }
            )

        return detections

    def _filter_candidates(
        self,
        candidates: list[dict[str, Any]],
        image_width: int,
        image_height: int,
    ) -> list[dict[str, Any]]:
        image_area = image_width * image_height
        valid: list[dict[str, Any]] = []

        for candidate in candidates:
            bbox = candidate["bbox"]
            x1, y1, x2, y2 = bbox

            box_w = max(0, x2 - x1)
            box_h = max(0, y2 - y1)
            box_area = box_w * box_h

            if box_area <= 0:
                continue

            area_ratio = box_area / image_area
            aspect_ratio = box_w / max(box_h, 1)
            confidence = float(candidate.get("confidence", 0.0))

            # Reject tiny background detections.
            if area_ratio < self.min_face_area_ratio:
                continue

            # Reject huge detections that are probably wrong.
            if area_ratio > self.max_face_area_ratio:
                continue

            # Human face bbox usually not extremely wide/narrow.
            if not 0.55 <= aspect_ratio <= 1.45:
                continue

            # Reject low confidence MediaPipe detections.
            if candidate["method"].startswith("mediapipe") and confidence < self.min_confidence:
                continue

            # Haar fallback must be strong enough to count as a valid primary.
            if candidate["method"].startswith("opencv_haar") and confidence < 0.55:
                continue

            # Reject faces very close to border unless large/clear.
            border_margin_x = image_width * 0.03
            border_margin_y = image_height * 0.03
            touches_border = (
                x1 <= border_margin_x
                or y1 <= border_margin_y
                or x2 >= image_width - border_margin_x
                or y2 >= image_height - border_margin_y
            )

            if touches_border and area_ratio < 0.10:
                continue

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # Prefer central/larger faces.
            image_center_x = image_width / 2
            image_center_y = image_height / 2

            center_distance = np.sqrt(
                ((center_x - image_center_x) / image_width) ** 2
                + ((center_y - image_center_y) / image_height) ** 2
            )

            score = (
                confidence * 0.45
                + min(area_ratio / 0.25, 1.0) * 0.35
                + max(0.0, 1.0 - center_distance * 2.0) * 0.20
            )

            valid.append(
                {
                    **candidate,
                    "area_ratio": round(float(area_ratio), 5),
                    "aspect_ratio": round(float(aspect_ratio), 3),
                    "score": round(float(score), 5),
                }
            )

        # Remove near-duplicate overlapping detections.
        return self._non_max_suppression(valid, iou_threshold=0.35)

    def _secondary_face_candidates(
        self,
        primary: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        px1, py1, px2, py2 = primary["bbox"]
        primary_area = max(1, (px2 - px1) * (py2 - py1))
        secondary: list[dict[str, Any]] = []

        for candidate in candidates:
            confidence = float(candidate.get("confidence", 0.0))
            if confidence < 0.60:
                continue

            x1, y1, x2, y2 = candidate["bbox"]
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < primary_area * 0.35:
                continue

            if self._iou(candidate["bbox"], primary["bbox"]) >= 0.30:
                continue

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            if px1 <= center_x <= px2 and py1 <= center_y <= py2:
                continue

            secondary.append(candidate)

        return secondary

    def _debug_payload(
        self,
        *,
        raw_count: int,
        filtered_count: int,
        primary_bbox: list[int] | None,
        secondary_bboxes: list[list[int]],
        reason: str,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "raw_face_count": int(raw_count),
            "filtered_face_count": int(filtered_count),
            "ignored_face_count": max(0, int(raw_count) - int(filtered_count)),
            "primary_face_bbox": [int(v) for v in primary_bbox] if primary_bbox else None,
            "secondary_face_bboxes": [[int(v) for v in bbox] for bbox in secondary_bboxes],
            "multi_face_decision_reason": reason,
        }
        if warnings:
            payload["warnings"] = warnings
        return payload

    def _non_max_suppression(
        self,
        candidates: list[dict[str, Any]],
        iou_threshold: float,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
        selected: list[dict[str, Any]] = []

        for candidate in candidates:
            keep = True
            for chosen in selected:
                if self._iou(candidate["bbox"], chosen["bbox"]) > iou_threshold:
                    keep = False
                    break

            if keep:
                selected.append(candidate)

        return selected

    def _iou(self, a: list[int], b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

        union = area_a + area_b - inter_area

        if union <= 0:
            return 0.0

        return inter_area / union

    def _side_face_likely(self, bbox: list[int]) -> bool:
        x1, y1, x2, y2 = bbox
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        ratio = width / height

        return ratio < 0.55 or ratio > 1.45

    def _empty(self, error: str) -> dict[str, Any]:
        return {
            "bbox": None,
            "confidence": 0.0,
            "method": "smart_face_detector",
            "multi_face": False,
            "num_faces": 0,
            "side_face_likely": False,
            "error": error,
            "candidates": [],
            "valid_candidates": [],
            "debug": self._debug_payload(
                raw_count=0,
                filtered_count=0,
                primary_bbox=None,
                secondary_bboxes=[],
                reason=error,
            ),
        }
