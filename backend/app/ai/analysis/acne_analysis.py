from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.postprocessing import write_heatmap_artifact, write_mask_artifact
from backend.app.ai.models.detection.yolo_acne_detector import YOLOAcneDetector
from backend.app.ai.models.segmentation.acne_refinement_unet import AcneRefinementUNet


class AcneAnalysis:
    def __init__(self) -> None:
        self.detector = YOLOAcneDetector()
        self.refiner = AcneRefinementUNet()

    def run(self, image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray], scan_dir: Path) -> dict[str, Any]:
        det = self.detector.predict(image_bgr)
        raw_detections = det.get("detections", [])
        detections = self._filter_detections(raw_detections, clean_skin_mask)
        if det.get("status") == "model_not_available":
            fallback = self._classical_fallback(image_bgr, clean_skin_mask, regions)
            mask = fallback["mask"]
            return {
                "status": "success",
                "method": "classical_red_spot_fallback",
                "label": "AI-estimated acne-like visual indicators",
                "detections": fallback["detections"],
                "lesion_like_count": fallback["lesion_count_estimate"],
                "lesion_count_estimate": fallback["lesion_count_estimate"],
                "confidence": fallback["confidence"],
                "model_status": det,
                "refinement_status": {"status": "not_run", "reason": "model_not_available"},
                "mask_url": write_mask_artifact(scan_dir, "acne_mask", mask),
                "heatmap_url": write_heatmap_artifact(scan_dir, "acne_heatmap", mask) if fallback["score"] > 0 else None,
                "regions": fallback["regions"],
                "score": fallback["score"],
                "severity": fallback["severity"],
                "summary": fallback["summary"],
            }

        ref = self.refiner.refine(image_bgr, detections)
        mask = ref["mask"]
        mask = ((mask > 0) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        count = len(detections)
        score = self._score_from_detections(detections, clean_skin_mask)
        severity = _severity(score)
        return {
            "status": det["status"],
            "method": "yolov8n_detection_unet_refinement",
            "label": "AI-estimated acne-like visual indicators",
            "detections": detections,
            "lesion_like_count": count,
            "lesion_count_estimate": count,
            "confidence": det.get("confidence") if count else 0.85,
            "model_status": det,
            "refinement_status": {k: v for k, v in ref.items() if k != "mask"},
            "mask_url": write_mask_artifact(scan_dir, "acne_mask", mask),
            "heatmap_url": write_heatmap_artifact(scan_dir, "acne_heatmap", mask) if score > 0 else None,
            "regions": {},
            "score": score,
            "severity": severity,
            "summary": _summary(score, count, "YOLO acne detector"),
        }

    @staticmethod
    def _filter_detections(detections: list[dict[str, Any]], clean_skin_mask: np.ndarray) -> list[dict[str, Any]]:
        h, w = clean_skin_mask.shape[:2]
        skin_area = max(1, int(np.sum(clean_skin_mask > 0)))
        out: list[dict[str, Any]] = []
        for detection in detections:
            bbox = detection.get("bbox_xyxy")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
            x1, x2 = min(x1, w - 1), min(x2, w)
            y1, y2 = min(y1, h - 1), min(y2, h)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 2 or bh <= 2:
                continue
            box_area = bw * bh
            if box_area < 6 or box_area > skin_area * 0.08:
                continue
            region = clean_skin_mask[y1:y2, x1:x2]
            if region.size == 0 or float(np.mean(region > 0)) < 0.45:
                continue
            out.append(detection)
        return out

    @staticmethod
    def _score_from_detections(detections: list[dict[str, Any]], clean_skin_mask: np.ndarray) -> int:
        if not detections:
            return 0
        skin_area = max(1, int(np.sum(clean_skin_mask > 0)))
        area_score = 0.0
        conf_score = 0.0
        for detection in detections:
            x1, y1, x2, y2 = detection.get("bbox_xyxy", [0, 0, 0, 0])
            area_score += min(8.0, ((x2 - x1) * (y2 - y1)) / skin_area * 1800.0)
            conf_score += float(detection.get("confidence") or 0.35) * 4.0
        count_score = min(55.0, len(detections) * 8.0)
        return int(round(max(0.0, min(100.0, count_score + area_score + conf_score))))

    @staticmethod
    def _classical_fallback(image_bgr: np.ndarray, clean_skin_mask: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, Any]:
        if not np.any(clean_skin_mask):
            return {
                "mask": np.zeros_like(clean_skin_mask),
                "detections": [],
                "lesion_count_estimate": None,
                "score": 0,
                "severity": "none",
                "confidence": 0.0,
                "regions": {},
                "summary": "Acne-like visual indicators could not be estimated because no usable skin region was found.",
            }
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        a = lab[:, :, 1].astype(np.float32)
        sat = hsv[:, :, 1].astype(np.float32)
        baseline_a = float(np.median(a[clean_skin_mask > 0]))
        baseline_s = float(np.median(sat[clean_skin_mask > 0]))
        candidate = ((a > baseline_a + 9) & (sat > baseline_s + 12) & (clean_skin_mask > 0)).astype(np.uint8) * 255
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
        detections: list[dict[str, Any]] = []
        mask = np.zeros_like(clean_skin_mask)
        skin_area = max(1, int(np.sum(clean_skin_mask > 0)))
        for idx in range(1, num):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            if area < 8 or area > skin_area * 0.02:
                continue
            circularity = min(bw, bh) / max(1, max(bw, bh))
            if circularity < 0.35:
                continue
            mask[labels == idx] = 255
            detections.append({"bbox_xyxy": [x, y, x + bw, y + bh], "confidence": 0.38, "label": "red_spot_like"})
        score = int(round(min(100.0, len(detections) * 7.0 + (np.sum(mask > 0) / skin_area) * 500.0)))
        return {
            "mask": mask,
            "detections": detections,
            "lesion_count_estimate": len(detections),
            "score": score,
            "severity": _severity(score),
            "confidence": 0.45 if detections else 0.55,
            "regions": _region_hits(mask, regions),
            "summary": _summary(score, len(detections), "low-confidence fallback redness/spot analysis"),
        }


def _severity(score: int | float) -> str:
    if score <= 10:
        return "none"
    if score <= 35:
        return "mild"
    if score <= 65:
        return "moderate"
    return "high"


def _summary(score: int | float, count: int, method: str) -> str:
    if score <= 10:
        return "No strong acne-like visual indicators detected."
    if score <= 35:
        return f"Mild acne-like visual indicators detected from {count} spot-like regions using {method}."
    if score <= 65:
        return f"Moderate acne-like visual indicators detected from {count} spot-like regions using {method}."
    return f"High acne-like visual indicators detected from {count} spot-like regions using {method}."


def _region_hits(mask: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, region in regions.items():
        denom = max(1, int(np.sum(region > 0)))
        out[name] = round(float(np.sum((mask > 0) & (region > 0)) / denom * 100.0), 2)
    return out
