"""
acne_pipeline.py
Production-grade acne analysis pipeline for AI dermatology platform.

Responsibilities:
- Detect acne lesions
- Crop lesion regions
- Classify lesions
- Estimate AI acne severity
- Generate heatmaps and overlays
- Return one JSON-safe FastAPI-compatible response

Note:
This module does NOT generate fake predictions.
If detection/classification models are missing, errors are returned clearly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from acne_detector import AcneDetector
from acne_classifier import AcneClassifier
from acne_severity import AcneSeverityScorer
from acne_heatmap import AcneHeatmapGenerator


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)


@dataclass
class AcnePipelineConfig:
    detector_model_path: str
    classifier_model_path: Optional[str] = None
    detector_confidence_threshold: float = 0.35
    detector_iou_threshold: float = 0.45
    device: str = "auto"
    min_crop_size: int = 8
    enable_classifier_fallback: bool = True
    save_outputs: bool = False
    output_dir: Optional[str] = None


class AcneAnalysisPipeline:
    """
    High-level acne analysis pipeline.

    Flow:
    image -> detection -> crop lesions -> classification -> severity -> heatmap
    """

    def __init__(self, config: AcnePipelineConfig) -> None:
        self.config = config

        self.detector = AcneDetector(
            model_path=config.detector_model_path,
            confidence_threshold=config.detector_confidence_threshold,
            iou_threshold=config.detector_iou_threshold,
            device=config.device,
        )

        self.classifier = AcneClassifier(
            model_path=config.classifier_model_path,
            device=config.device,
            enable_fallback=config.enable_classifier_fallback,
        )

        self.severity_scorer = AcneSeverityScorer()
        self.heatmap_generator = AcneHeatmapGenerator()

        if config.save_outputs and config.output_dir:
            Path(config.output_dir).mkdir(parents=True, exist_ok=True)

        logger.info("AcneAnalysisPipeline initialized successfully")

    def analyze(
        self,
        image: np.ndarray,
        facial_region_map: Optional[dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Run full acne analysis.

        Args:
            image:
                OpenCV BGR image as NumPy array.

            facial_region_map:
                Optional facial region metadata/masks.

            request_id:
                Optional request identifier for tracing logs.

        Returns:
            JSON-safe acne analysis result.
        """

        start_time = time.perf_counter()
        request_id = request_id or "unknown"

        try:
            self._validate_image(image)

            logger.info("[%s] Starting acne analysis", request_id)

            detections = self.detector.detect(
                image=image,
                facial_region_map=facial_region_map,
            )

            detections = self._normalize_detections(detections)

            if not detections:
                logger.info("[%s] No acne lesions detected", request_id)

                return self._json_safe(
                    {
                        "success": True,
                        "request_id": request_id,
                        "message": "No acne lesions detected.",
                        "ai_disclaimer": "This is an AI-estimated skin analysis, not a medical diagnosis.",
                        "image": self._image_metadata(image),
                        "detections": [],
                        "classified_lesions": [],
                        "severity": self.severity_scorer.calculate(
                            detections=[],
                            facial_region_map=facial_region_map,
                        ),
                        "heatmap": None,
                        "processing_time_ms": self._elapsed_ms(start_time),
                    }
                )

            crops, valid_detections = self._crop_detected_lesions(
                image=image,
                detections=detections,
            )

            if not crops:
                logger.warning("[%s] Detections found but no valid crops created", request_id)

                return self._json_safe(
                    {
                        "success": False,
                        "request_id": request_id,
                        "error": {
                            "type": "InvalidCropError",
                            "message": "Acne detections were found, but valid lesion crops could not be created.",
                        },
                        "detections": detections,
                        "processing_time_ms": self._elapsed_ms(start_time),
                    }
                )

            classification_results = self.classifier.classify_batch(crops)

            classified_lesions = self._merge_detection_and_classification(
                detections=valid_detections,
                classifications=classification_results,
            )

            severity_report = self.severity_scorer.calculate(
                detections=classified_lesions,
                facial_region_map=facial_region_map,
            )

            output_paths = self._build_output_paths(request_id)

            heatmap_result = self.heatmap_generator.generate(
                image=image,
                detections=classified_lesions,
                facial_region_map=facial_region_map,
                output_path=output_paths.get("heatmap_overlay"),
            )

            result = {
                "success": True,
                "request_id": request_id,
                "ai_disclaimer": "This is an AI-estimated skin analysis, not a medical diagnosis.",
                "image": self._image_metadata(image),
                "summary": {
                    "total_detected_lesions": len(detections),
                    "total_classified_lesions": len(classified_lesions),
                    "severity_level": severity_report.get("severity_level"),
                    "final_severity_score": severity_report.get("final_acne_severity_score"),
                    "most_affected_regions": severity_report.get("most_affected_regions", []),
                },
                "detections": detections,
                "classified_lesions": classified_lesions,
                "severity": severity_report,
                "heatmap": heatmap_result,
                "output_paths": output_paths if self.config.save_outputs else {},
                "processing_time_ms": self._elapsed_ms(start_time),
            }

            logger.info(
                "[%s] Acne analysis completed in %.2f ms",
                request_id,
                result["processing_time_ms"],
            )

            return self._json_safe(result)

        except FileNotFoundError as exc:
            logger.exception("[%s] Model file missing", request_id)

            return self._error_response(
                request_id=request_id,
                start_time=start_time,
                error_type="ModelFileNotFoundError",
                message=str(exc),
            )

        except ValueError as exc:
            logger.exception("[%s] Invalid input", request_id)

            return self._error_response(
                request_id=request_id,
                start_time=start_time,
                error_type="InvalidInputError",
                message=str(exc),
            )

        except Exception as exc:
            logger.exception("[%s] Acne pipeline failed", request_id)

            return self._error_response(
                request_id=request_id,
                start_time=start_time,
                error_type=exc.__class__.__name__,
                message="Acne analysis failed. Check logs for details.",
                details=str(exc),
            )

    def _crop_detected_lesions(
        self,
        image: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
        crops: list[np.ndarray] = []
        valid_detections: list[dict[str, Any]] = []

        height, width = image.shape[:2]

        for detection in detections:
            bbox = detection.get("bbox") or detection.get("box") or detection.get("xyxy")

            if bbox is None or len(bbox) != 4:
                logger.warning("Skipping detection with invalid bbox: %s", detection)
                continue

            x1, y1, x2, y2 = map(int, bbox)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                logger.warning("Skipping detection with empty bbox: %s", bbox)
                continue

            crop = image[y1:y2, x1:x2]

            if (
                crop.size == 0
                or crop.shape[0] < self.config.min_crop_size
                or crop.shape[1] < self.config.min_crop_size
            ):
                logger.warning("Skipping too-small lesion crop: %s", bbox)
                continue

            normalized_detection = dict(detection)
            normalized_detection["bbox"] = [x1, y1, x2, y2]
            normalized_detection["crop_shape"] = list(crop.shape)

            crops.append(crop)
            valid_detections.append(normalized_detection)

        return crops, valid_detections

    def _merge_detection_and_classification(
        self,
        detections: list[dict[str, Any]],
        classifications: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []

        for detection, classification in zip(detections, classifications):
            item = dict(detection)

            item["predicted_acne_type"] = classification.get("predicted_class")
            item["classification_confidence"] = classification.get("confidence")
            item["class_probability_distribution"] = classification.get(
                "probability_distribution", {}
            )
            item["severity_hint"] = classification.get("severity_hint")
            item["classifier_used_fallback"] = classification.get("used_fallback", False)

            merged.append(item)

        return merged

    def _normalize_detections(self, detections: Any) -> list[dict[str, Any]]:
        if detections is None:
            return []

        if isinstance(detections, dict):
            if "detections" in detections:
                detections = detections["detections"]
            else:
                detections = [detections]

        if not isinstance(detections, list):
            raise ValueError("Detector output must be a list or dict containing 'detections'.")

        normalized: list[dict[str, Any]] = []

        for item in detections:
            if hasattr(item, "__dict__"):
                item = vars(item)

            if not isinstance(item, dict):
                logger.warning("Skipping invalid detection item: %s", item)
                continue

            normalized.append(dict(item))

        return normalized

    def _build_output_paths(self, request_id: str) -> dict[str, str]:
        if not self.config.save_outputs or not self.config.output_dir:
            return {}

        base = Path(self.config.output_dir)

        return {
            "heatmap_overlay": str(base / f"{request_id}_acne_heatmap_overlay.png"),
        }

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if image is None:
            raise ValueError("Input image cannot be None.")

        if not isinstance(image, np.ndarray):
            raise ValueError("Input image must be a NumPy array.")

        if image.ndim not in (2, 3):
            raise ValueError("Input image must be grayscale or BGR/RGB image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("Input image must have 3 or 4 channels.")

    @staticmethod
    def _image_metadata(image: np.ndarray) -> dict[str, Any]:
        return {
            "height": int(image.shape[0]),
            "width": int(image.shape[1]),
            "channels": int(image.shape[2]) if image.ndim == 3 else 1,
            "dtype": str(image.dtype),
        }

    @staticmethod
    def _elapsed_ms(start_time: float) -> float:
        return round((time.perf_counter() - start_time) * 1000, 2)

    def _error_response(
        self,
        request_id: str,
        start_time: float,
        error_type: str,
        message: str,
        details: Optional[str] = None,
    ) -> dict[str, Any]:
        error = {
            "type": error_type,
            "message": message,
        }

        if details:
            error["details"] = details

        return self._json_safe(
            {
                "success": False,
                "request_id": request_id,
                "error": error,
                "ai_disclaimer": "This is an AI-estimated skin analysis, not a medical diagnosis.",
                "processing_time_ms": self._elapsed_ms(start_time),
            }
        )

    def _json_safe(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, (str, int, float, bool)):
            return obj

        if isinstance(obj, np.integer):
            return int(obj)

        if isinstance(obj, np.floating):
            return float(obj)

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, Path):
            return str(obj)

        if isinstance(obj, dict):
            return {str(k): self._json_safe(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple, set)):
            return [self._json_safe(v) for v in obj]

        if hasattr(obj, "__dataclass_fields__"):
            return self._json_safe(asdict(obj))

        return str(obj)


def load_image_from_path(image_path: str) -> np.ndarray:
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")

    return image
