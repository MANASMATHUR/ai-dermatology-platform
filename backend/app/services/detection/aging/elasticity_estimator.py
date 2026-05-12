"""
elasticity_estimator.py
=======================

Production-grade visible skin elasticity proxy estimator for an AI dermatology platform.

Responsibility:
Estimate visible skin elasticity-related proxy indicators from face/skin images.

IMPORTANT:
This module does NOT diagnose skin health or clinically measure elasticity.
It produces AI-estimated visual proxy indicators based on image geometry,
texture, wrinkles/fine lines, under-eye cues, cheek firmness cues, and jawline definition.

Designed for:
- FastAPI backends
- OpenCV / NumPy image pipelines
- MediaPipe Face Mesh landmarks
- Optional segmentation masks
- Future deep-aging / age-estimation model integration

Author: AI Dermatology Platform
Version: 2.0.0
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)

logger.setLevel(logging.INFO)


# =============================================================================
# Type aliases
# =============================================================================

ImageArray = np.ndarray
MaskArray = np.ndarray
Point2D = Tuple[float, float]
BBox = Tuple[int, int, int, int]


# =============================================================================
# Constants
# =============================================================================

MODULE_NAME = "elasticity_estimator"
MODULE_VERSION = "2.0.0"

DISCLAIMER = (
    "This is an AI-estimated visual proxy for skin elasticity indicators. "
    "It is not a clinical diagnosis, medical measurement, or substitute for "
    "professional dermatological evaluation."
)

SUPPORTED_REGION_NAMES = {
    "global_face",
    "left_cheek",
    "right_cheek",
    "under_eye_left",
    "under_eye_right",
    "jawline",
    "lower_face",
    "neck",
}


# MediaPipe Face Mesh landmark indices.
# These are used only when enough landmarks are available.
# The code safely falls back to generic point-cloud geometry otherwise.
MEDIAPIPE_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109,
]

MEDIAPIPE_JAWLINE = [
    234, 93, 132, 58, 172, 136, 150, 149, 176,
    148, 152, 377, 400, 378, 379, 365, 397,
    288, 361, 323, 454,
]

MEDIAPIPE_LEFT_CHEEK = [50, 101, 118, 119, 100, 47, 126, 209, 49, 203, 206, 216]
MEDIAPIPE_RIGHT_CHEEK = [280, 330, 347, 348, 329, 277, 355, 429, 279, 423, 426, 436]

MEDIAPIPE_LEFT_UNDER_EYE = [130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110]
MEDIAPIPE_RIGHT_UNDER_EYE = [359, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339]

MEDIAPIPE_LOWER_FACE = [
    172, 136, 150, 149, 176, 148, 152, 377,
    400, 378, 379, 365, 397, 288, 361, 323,
    454, 356, 389, 251, 284, 332, 297, 338,
]


# =============================================================================
# Enums
# =============================================================================

class ElasticityRegion(str, Enum):
    GLOBAL_FACE = "global_face"
    LEFT_CHEEK = "left_cheek"
    RIGHT_CHEEK = "right_cheek"
    UNDER_EYE_LEFT = "under_eye_left"
    UNDER_EYE_RIGHT = "under_eye_right"
    JAWLINE = "jawline"
    LOWER_FACE = "lower_face"
    NECK = "neck"


class ConfidenceLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class InputQualityLevel(str, Enum):
    POOR = "poor"
    FAIR = "fair"
    GOOD = "good"


class LandmarkSource(str, Enum):
    NONE = "none"
    MEDIAPIPE_LIKE = "mediapipe_like"
    GENERIC = "generic"


# =============================================================================
# Config
# =============================================================================

@dataclass(slots=True)
class ElasticityEstimatorConfig:
    """
    Runtime configuration.

    Notes:
    - Scores are 0-100.
    - Higher elasticity score means stronger visible firmness / definition proxy.
    - Higher sagging indicator score means stronger visible laxity/sagging proxy.
    """

    min_image_width: int = 128
    min_image_height: int = 128
    max_processing_side: int = 1400

    min_region_area_px: int = 400
    min_landmarks_for_geometry: int = 20
    mediapipe_landmark_count_threshold: int = 420

    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    gaussian_blur_kernel: int = 3

    canny_low_threshold: int = 45
    canny_high_threshold: int = 135

    use_neck_if_visible: bool = True

    # Final score weights.
    geometry_weight: float = 0.30
    texture_weight: float = 0.30
    wrinkle_fine_line_weight: float = 0.20
    region_consistency_weight: float = 0.10
    jawline_weight: float = 0.10

    # If deep model hook is provided later, it can influence the score.
    deep_model_blend_weight: float = 0.25

    # Quality gates.
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    min_contrast: float = 12.0
    min_sharpness_laplacian_var: float = 12.0

    # Output behavior.
    clamp_scores: bool = True
    include_debug_metrics: bool = True

    # Future hooks.
    enable_deep_model_hook: bool = False
    deep_model_name: Optional[str] = None


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass(slots=True)
class ImageQualityReport:
    brightness: float
    contrast: float
    sharpness: float
    quality_score: float
    quality_level: str
    warnings: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "brightness": _round_float(self.brightness),
            "contrast": _round_float(self.contrast),
            "sharpness": _round_float(self.sharpness),
            "quality_score": _round_float(self.quality_score),
            "quality_level": self.quality_level,
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class LandmarkReport:
    source: str
    count: int
    usable_for_geometry: bool
    usable_for_mediapipe_regions: bool
    face_bbox: Optional[List[int]]

    def to_json(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "count": int(self.count),
            "usable_for_geometry": bool(self.usable_for_geometry),
            "usable_for_mediapipe_regions": bool(self.usable_for_mediapipe_regions),
            "face_bbox": self.face_bbox,
        }


@dataclass(slots=True)
class RegionElasticityIndicators:
    region: str
    bbox: Optional[List[int]]
    firmness_proxy_score: float
    sagging_indicator_score: float
    texture_smoothness_score: float
    line_density_score: float
    shadow_fold_proxy_score: float
    jawline_edge_definition_score: float
    confidence: float
    notes: List[str] = field(default_factory=list)
    debug_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, include_debug_metrics: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "region": self.region,
            "bbox": self.bbox,
            "firmness_proxy_score": _round_float(self.firmness_proxy_score),
            "sagging_indicator_score": _round_float(self.sagging_indicator_score),
            "texture_smoothness_score": _round_float(self.texture_smoothness_score),
            "line_density_score": _round_float(self.line_density_score),
            "shadow_fold_proxy_score": _round_float(self.shadow_fold_proxy_score),
            "jawline_edge_definition_score": _round_float(self.jawline_edge_definition_score),
            "confidence": _round_float(self.confidence),
            "notes": self.notes,
        }

        if include_debug_metrics:
            payload["debug_metrics"] = _json_safe(self.debug_metrics)

        return payload


@dataclass(slots=True)
class ElasticityAnalysisResult:
    elasticity_score: float
    confidence_score: float
    confidence_level: str

    skin_firmness_proxy_score: float
    sagging_indicator_score: float
    cheek_firmness_proxy_score: float
    under_eye_laxity_proxy_score: float
    jawline_definition_proxy_score: float

    region_wise_elasticity_indicators: Dict[str, Dict[str, Any]]

    explanation: str
    warnings: List[str]
    image_quality: Dict[str, Any]
    landmark_report: Dict[str, Any]
    metadata: Dict[str, Any]

    def to_json(self) -> Dict[str, Any]:
        return {
            "elasticity_score": _round_float(self.elasticity_score),
            "confidence_score": _round_float(self.confidence_score),
            "confidence_level": self.confidence_level,

            "skin_firmness_proxy_score": _round_float(self.skin_firmness_proxy_score),
            "sagging_indicator_score": _round_float(self.sagging_indicator_score),
            "cheek_firmness_proxy_score": _round_float(self.cheek_firmness_proxy_score),
            "under_eye_laxity_proxy_score": _round_float(self.under_eye_laxity_proxy_score),
            "jawline_definition_proxy_score": _round_float(self.jawline_definition_proxy_score),

            "region_wise_elasticity_indicators": self.region_wise_elasticity_indicators,

            "explanation": self.explanation,
            "warnings": self.warnings,
            "image_quality": self.image_quality,
            "landmark_report": self.landmark_report,
            "metadata": _json_safe(self.metadata),
            "disclaimer": DISCLAIMER,
        }


# =============================================================================
# Main Estimator
# =============================================================================

class ElasticityEstimator:
    """
    Production-grade visible skin elasticity proxy estimator.

    Public method:
        estimate(...)

    Main inputs:
        - image: OpenCV / NumPy image
        - face_landmarks: optional MediaPipe-style or generic landmarks
        - region_masks: optional region masks
        - wrinkle_metrics: optional WrinkleDetector output
        - fine_line_metrics: optional FineLineAnalyzer output
        - age_estimation: optional future model output

    Output:
        JSON-safe dictionary for FastAPI.
    """

    def __init__(self, config: Optional[ElasticityEstimatorConfig] = None) -> None:
        self.config = config or ElasticityEstimatorConfig()
        self._deep_model: Optional[Any] = None

        self._validate_config()

        if self.config.enable_deep_model_hook:
            self._initialize_deep_model_hook()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def estimate(
        self,
        image: ImageArray,
        face_landmarks: Optional[Any] = None,
        region_masks: Optional[Mapping[str, MaskArray]] = None,
        wrinkle_metrics: Optional[Mapping[str, Any]] = None,
        fine_line_metrics: Optional[Mapping[str, Any]] = None,
        age_estimation: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Estimate visible elasticity indicators.

        Args:
            image:
                OpenCV image as NumPy array. Supports BGR, RGB-like, grayscale, BGRA.
            face_landmarks:
                Optional landmarks.
                Supported:
                    - MediaPipe landmarks with .x and .y
                    - list of dicts with x/y
                    - list of tuples/lists
                    - np.ndarray Nx2 or Nx3
            region_masks:
                Optional region masks.
                Keys:
                    global_face, left_cheek, right_cheek, under_eye_left,
                    under_eye_right, jawline, lower_face, neck.
            wrinkle_metrics:
                Optional output from wrinkle_detector.py.
            fine_line_metrics:
                Optional output from fine_line_analysis.py.
            age_estimation:
                Optional future deep age/aging model output.
            request_id:
                Optional request id for traceability.

        Returns:
            JSON-safe dictionary.
        """

        start_time = time.perf_counter()
        warnings: List[str] = []

        try:
            original_image = self._validate_image(image)
            processed_image, resize_scale = self._resize_for_processing(original_image)
            height, width = processed_image.shape[:2]

            gray = self._to_gray(processed_image)
            quality_report = self._assess_image_quality(gray)

            warnings.extend(quality_report.warnings)

            normalized_gray = self._normalize_lighting(gray)

            landmarks = self._parse_landmarks(
                face_landmarks=face_landmarks,
                image_width=width,
                image_height=height,
                resize_scale=resize_scale,
            )

            landmark_report = self._build_landmark_report(
                landmarks=landmarks,
                image_width=width,
                image_height=height,
            )

            if not landmark_report.usable_for_geometry:
                warnings.append(
                    "Face landmarks are missing or insufficient. "
                    "Geometry-based elasticity analysis is limited."
                )

            validated_masks = self._validate_region_masks(
                region_masks=region_masks,
                image_width=width,
                image_height=height,
                resize_scale=resize_scale,
            )

            region_bboxes = self._build_region_bboxes(
                image_shape=processed_image.shape,
                landmarks=landmarks,
                region_masks=validated_masks,
                landmark_report=landmark_report,
            )

            if not region_bboxes:
                raise RuntimeError("No valid facial regions could be created.")

            region_indicators = self._estimate_region_indicators(
                gray=normalized_gray,
                original_gray=gray,
                region_bboxes=region_bboxes,
                region_masks=validated_masks,
                landmarks=landmarks,
                landmark_report=landmark_report,
            )

            if not region_indicators:
                raise RuntimeError("No valid region indicators could be computed.")

            geometry_metrics = self._estimate_geometry_metrics(
                landmarks=landmarks,
                landmark_report=landmark_report,
            )

            external_line_penalty = self._extract_external_line_penalty(
                wrinkle_metrics=wrinkle_metrics,
                fine_line_metrics=fine_line_metrics,
            )

            deep_model_score = self._run_deep_model_hook(
                image=processed_image,
                landmarks=landmarks,
                age_estimation=age_estimation,
            )

            processing_time_ms = (time.perf_counter() - start_time) * 1000.0

            result = self._aggregate_scores(
                region_indicators=region_indicators,
                geometry_metrics=geometry_metrics,
                external_line_penalty=external_line_penalty,
                deep_model_score=deep_model_score,
                image_quality_report=quality_report,
                landmark_report=landmark_report,
                warnings=warnings,
                request_id=request_id,
                original_shape=original_image.shape,
                processed_shape=processed_image.shape,
                processing_time_ms=processing_time_ms,
            )

            return result.to_json()

        except Exception as exc:
            processing_time_ms = (time.perf_counter() - start_time) * 1000.0
            logger.exception("Elasticity estimation failed: %s", exc)
            return self._error_response(
                error_message=str(exc),
                request_id=request_id,
                processing_time_ms=processing_time_ms,
            )

    # -------------------------------------------------------------------------
    # Config validation
    # -------------------------------------------------------------------------

    def _validate_config(self) -> None:
        weight_sum = (
            self.config.geometry_weight
            + self.config.texture_weight
            + self.config.wrinkle_fine_line_weight
            + self.config.region_consistency_weight
            + self.config.jawline_weight
        )

        if weight_sum <= 0:
            raise ValueError("Score weights must sum to a positive value.")

        if self.config.min_image_width <= 0 or self.config.min_image_height <= 0:
            raise ValueError("Minimum image dimensions must be positive.")

        if self.config.max_processing_side < 256:
            raise ValueError("max_processing_side should be at least 256.")

    # -------------------------------------------------------------------------
    # Image validation / preprocessing
    # -------------------------------------------------------------------------

    def _validate_image(self, image: ImageArray) -> ImageArray:
        if image is None:
            raise ValueError("Input image is None.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array / OpenCV image.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim not in (2, 3):
            raise ValueError(
                f"Unsupported image dimension: {image.ndim}. Expected 2D or 3D image."
            )

        height, width = image.shape[:2]

        if width < self.config.min_image_width or height < self.config.min_image_height:
            raise ValueError(
                f"Image too small. Minimum size is "
                f"{self.config.min_image_width}x{self.config.min_image_height}. "
                f"Got {width}x{height}."
            )

        if image.dtype != np.uint8:
            image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
            image = np.clip(image, 0, 255).astype(np.uint8)

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        if image.shape[2] != 3:
            raise ValueError("Input image must have 1, 3, or 4 channels.")

        return image

    def _resize_for_processing(self, image: ImageArray) -> Tuple[ImageArray, float]:
        height, width = image.shape[:2]
        max_side = max(height, width)

        if max_side <= self.config.max_processing_side:
            return image.copy(), 1.0

        scale = self.config.max_processing_side / float(max_side)
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        return resized, scale

    def _to_gray(self, image: ImageArray) -> ImageArray:
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _normalize_lighting(self, gray: ImageArray) -> ImageArray:
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size,
        )
        enhanced = clahe.apply(gray)

        kernel = self.config.gaussian_blur_kernel
        if kernel <= 1:
            return enhanced

        if kernel % 2 == 0:
            kernel += 1

        return cv2.GaussianBlur(enhanced, (kernel, kernel), 0)

    def _assess_image_quality(self, gray: ImageArray) -> ImageQualityReport:
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        warnings: List[str] = []

        brightness_score = 100.0
        if brightness < self.config.min_brightness:
            warnings.append("Image appears too dark; elasticity proxy confidence may be reduced.")
            brightness_score = self._scale_range(brightness, 0.0, self.config.min_brightness, 0.0, 60.0)
        elif brightness > self.config.max_brightness:
            warnings.append("Image appears overexposed; elasticity proxy confidence may be reduced.")
            brightness_score = self._scale_range(255.0 - brightness, 0.0, 255.0 - self.config.max_brightness, 0.0, 60.0)

        contrast_score = self._scale_range(contrast, 0.0, 55.0, 0.0, 100.0)
        if contrast < self.config.min_contrast:
            warnings.append("Image contrast is low; fine texture and line analysis may be less reliable.")

        sharpness_score = self._scale_range(sharpness, 0.0, 140.0, 0.0, 100.0)
        if sharpness < self.config.min_sharpness_laplacian_var:
            warnings.append("Image may be blurry; region texture analysis may be less reliable.")

        quality_score = self._clamp_score(
            0.35 * brightness_score + 0.30 * contrast_score + 0.35 * sharpness_score
        )

        if quality_score >= 70:
            quality_level = InputQualityLevel.GOOD.value
        elif quality_score >= 45:
            quality_level = InputQualityLevel.FAIR.value
        else:
            quality_level = InputQualityLevel.POOR.value

        return ImageQualityReport(
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            quality_score=quality_score,
            quality_level=quality_level,
            warnings=warnings,
        )

    # -------------------------------------------------------------------------
    # Landmark handling
    # -------------------------------------------------------------------------

    def _parse_landmarks(
        self,
        face_landmarks: Optional[Any],
        image_width: int,
        image_height: int,
        resize_scale: float,
    ) -> Optional[List[Point2D]]:
        if face_landmarks is None:
            return None

        points: List[Point2D] = []

        try:
            if isinstance(face_landmarks, np.ndarray):
                arr = np.asarray(face_landmarks)

                if arr.ndim != 2 or arr.shape[1] < 2:
                    raise ValueError("Landmark array must have shape Nx2 or Nx3.")

                for row in arr:
                    x, y = float(row[0]), float(row[1])
                    points.append(
                        self._normalize_landmark_point(
                            x=x,
                            y=y,
                            image_width=image_width,
                            image_height=image_height,
                            resize_scale=resize_scale,
                        )
                    )

            elif isinstance(face_landmarks, Mapping):
                # Supports dicts like {"landmarks": [...]}
                possible = (
                    face_landmarks.get("landmarks")
                    or face_landmarks.get("points")
                    or face_landmarks.get("face_landmarks")
                )
                if possible is None:
                    raise ValueError("Landmark mapping does not contain landmarks/points.")
                return self._parse_landmarks(possible, image_width, image_height, resize_scale)

            elif isinstance(face_landmarks, Sequence):
                for landmark in face_landmarks:
                    if hasattr(landmark, "x") and hasattr(landmark, "y"):
                        x = float(landmark.x)
                        y = float(landmark.y)
                    elif isinstance(landmark, Mapping):
                        x = float(landmark["x"])
                        y = float(landmark["y"])
                    elif isinstance(landmark, Sequence) and len(landmark) >= 2:
                        x = float(landmark[0])
                        y = float(landmark[1])
                    else:
                        continue

                    points.append(
                        self._normalize_landmark_point(
                            x=x,
                            y=y,
                            image_width=image_width,
                            image_height=image_height,
                            resize_scale=resize_scale,
                        )
                    )

            else:
                logger.warning("Unsupported landmark object type: %s", type(face_landmarks))
                return None

            points = [
                (float(np.clip(x, 0, image_width - 1)), float(np.clip(y, 0, image_height - 1)))
                for x, y in points
                if math.isfinite(x) and math.isfinite(y)
            ]

            return points if points else None

        except Exception as exc:
            logger.warning("Could not parse face landmarks: %s", exc)
            return None

    def _normalize_landmark_point(
        self,
        x: float,
        y: float,
        image_width: int,
        image_height: int,
        resize_scale: float,
    ) -> Point2D:
        """
        Handles:
        - normalized MediaPipe coordinates: x/y in [0, 1]
        - pixel coordinates in original image
        - pixel coordinates already in resized image
        """

        if 0.0 <= x <= 1.5 and 0.0 <= y <= 1.5:
            return x * image_width, y * image_height

        # If image was resized, assume absolute landmarks likely came from original image.
        if resize_scale != 1.0:
            x *= resize_scale
            y *= resize_scale

        return x, y

    def _build_landmark_report(
        self,
        landmarks: Optional[List[Point2D]],
        image_width: int,
        image_height: int,
    ) -> LandmarkReport:
        if not landmarks:
            return LandmarkReport(
                source=LandmarkSource.NONE.value,
                count=0,
                usable_for_geometry=False,
                usable_for_mediapipe_regions=False,
                face_bbox=None,
            )

        count = len(landmarks)
        usable_for_geometry = count >= self.config.min_landmarks_for_geometry
        usable_for_mediapipe_regions = count >= self.config.mediapipe_landmark_count_threshold

        source = (
            LandmarkSource.MEDIAPIPE_LIKE.value
            if usable_for_mediapipe_regions
            else LandmarkSource.GENERIC.value
        )

        xs = np.array([p[0] for p in landmarks], dtype=np.float32)
        ys = np.array([p[1] for p in landmarks], dtype=np.float32)

        x1 = int(np.clip(np.percentile(xs, 2), 0, image_width - 1))
        y1 = int(np.clip(np.percentile(ys, 2), 0, image_height - 1))
        x2 = int(np.clip(np.percentile(xs, 98), x1 + 1, image_width))
        y2 = int(np.clip(np.percentile(ys, 98), y1 + 1, image_height))

        return LandmarkReport(
            source=source,
            count=count,
            usable_for_geometry=usable_for_geometry,
            usable_for_mediapipe_regions=usable_for_mediapipe_regions,
            face_bbox=[x1, y1, x2, y2],
        )

    # -------------------------------------------------------------------------
    # Mask handling
    # -------------------------------------------------------------------------

    def _validate_region_masks(
        self,
        region_masks: Optional[Mapping[str, MaskArray]],
        image_width: int,
        image_height: int,
        resize_scale: float,
    ) -> Dict[str, MaskArray]:
        if not region_masks:
            return {}

        validated: Dict[str, MaskArray] = {}

        for region_name, mask in region_masks.items():
            try:
                normalized_region = str(region_name)

                if normalized_region not in SUPPORTED_REGION_NAMES:
                    logger.warning("Ignoring unsupported region mask: %s", normalized_region)
                    continue

                if not isinstance(mask, np.ndarray):
                    logger.warning("Ignoring non-array mask for region: %s", normalized_region)
                    continue

                if mask.ndim == 3:
                    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

                if mask.dtype != np.uint8:
                    mask = np.nan_to_num(mask, nan=0.0, posinf=255.0, neginf=0.0)
                    mask = np.clip(mask, 0, 255).astype(np.uint8)

                # If mask came from original image while processing image was resized.
                if resize_scale != 1.0:
                    target_w = image_width
                    target_h = image_height
                    mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

                elif mask.shape[:2] != (image_height, image_width):
                    mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)

                binary_mask = ((mask > 0).astype(np.uint8)) * 255

                if int(np.sum(binary_mask > 0)) < self.config.min_region_area_px:
                    logger.warning("Ignoring tiny mask for region: %s", normalized_region)
                    continue

                validated[normalized_region] = binary_mask

            except Exception as exc:
                logger.warning("Failed to validate region mask %s: %s", region_name, exc)

        return validated

    # -------------------------------------------------------------------------
    # Region building
    # -------------------------------------------------------------------------

    def _build_region_bboxes(
        self,
        image_shape: Tuple[int, ...],
        landmarks: Optional[List[Point2D]],
        region_masks: Mapping[str, MaskArray],
        landmark_report: LandmarkReport,
    ) -> Dict[str, BBox]:
        height, width = image_shape[:2]

        mask_regions = self._build_mask_based_regions(region_masks, width, height)

        if landmark_report.usable_for_mediapipe_regions and landmarks:
            landmark_regions = self._build_mediapipe_region_bboxes(image_shape, landmarks)
        elif landmark_report.usable_for_geometry and landmarks:
            landmark_regions = self._build_generic_landmark_region_bboxes(image_shape, landmarks)
        else:
            landmark_regions = self._build_fallback_region_bboxes(width, height)

        # Masks override generated bboxes for precise segmentation.
        merged = dict(landmark_regions)
        merged.update(mask_regions)

        return self._sanitize_bboxes(merged, width, height)

    def _build_mask_based_regions(
        self,
        region_masks: Mapping[str, MaskArray],
        image_width: int,
        image_height: int,
    ) -> Dict[str, BBox]:
        regions: Dict[str, BBox] = {}

        for region_name, mask in region_masks.items():
            ys, xs = np.where(mask > 0)

            if len(xs) == 0 or len(ys) == 0:
                continue

            x1 = int(np.clip(xs.min(), 0, image_width - 1))
            y1 = int(np.clip(ys.min(), 0, image_height - 1))
            x2 = int(np.clip(xs.max() + 1, x1 + 1, image_width))
            y2 = int(np.clip(ys.max() + 1, y1 + 1, image_height))

            regions[region_name] = (x1, y1, x2, y2)

        return regions

    def _build_mediapipe_region_bboxes(
        self,
        image_shape: Tuple[int, ...],
        landmarks: List[Point2D],
    ) -> Dict[str, BBox]:
        height, width = image_shape[:2]

        regions: Dict[str, BBox] = {}

        regions[ElasticityRegion.GLOBAL_FACE.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_FACE_OVAL, width, height, pad_ratio=0.05
        )

        regions[ElasticityRegion.LEFT_CHEEK.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_LEFT_CHEEK, width, height, pad_ratio=0.25
        )

        regions[ElasticityRegion.RIGHT_CHEEK.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_RIGHT_CHEEK, width, height, pad_ratio=0.25
        )

        regions[ElasticityRegion.UNDER_EYE_LEFT.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_LEFT_UNDER_EYE, width, height, pad_ratio=0.35
        )

        regions[ElasticityRegion.UNDER_EYE_RIGHT.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_RIGHT_UNDER_EYE, width, height, pad_ratio=0.35
        )

        regions[ElasticityRegion.JAWLINE.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_JAWLINE, width, height, pad_ratio=0.15
        )

        regions[ElasticityRegion.LOWER_FACE.value] = self._bbox_from_indices(
            landmarks, MEDIAPIPE_LOWER_FACE, width, height, pad_ratio=0.08
        )

        if self.config.use_neck_if_visible:
            face_bbox = regions.get(ElasticityRegion.GLOBAL_FACE.value)
            if face_bbox:
                x1, y1, x2, y2 = face_bbox
                face_h = y2 - y1
                neck_y1 = y2
                neck_y2 = min(height, y2 + int(face_h * 0.28))
                neck_x1 = int(x1 + 0.25 * (x2 - x1))
                neck_x2 = int(x2 - 0.25 * (x2 - x1))
                if neck_y2 > neck_y1 + 10:
                    regions[ElasticityRegion.NECK.value] = (neck_x1, neck_y1, neck_x2, neck_y2)

        return regions

    def _build_generic_landmark_region_bboxes(
        self,
        image_shape: Tuple[int, ...],
        landmarks: List[Point2D],
    ) -> Dict[str, BBox]:
        height, width = image_shape[:2]

        points = np.array(landmarks, dtype=np.float32)
        xs = points[:, 0]
        ys = points[:, 1]

        x1 = int(np.clip(np.percentile(xs, 2), 0, width - 1))
        y1 = int(np.clip(np.percentile(ys, 2), 0, height - 1))
        x2 = int(np.clip(np.percentile(xs, 98), x1 + 1, width))
        y2 = int(np.clip(np.percentile(ys, 98), y1 + 1, height))

        return self._relative_face_regions(x1, y1, x2, y2, width, height)

    def _build_fallback_region_bboxes(self, width: int, height: int) -> Dict[str, BBox]:
        """
        Fallback assumes a roughly centered face.

        This keeps the module operational, but confidence is reduced when this path is used.
        """
        x1 = int(width * 0.18)
        x2 = int(width * 0.82)
        y1 = int(height * 0.08)
        y2 = int(height * 0.88)

        return self._relative_face_regions(x1, y1, x2, y2, width, height)

    def _relative_face_regions(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        image_width: int,
        image_height: int,
    ) -> Dict[str, BBox]:
        face_w = max(1, x2 - x1)
        face_h = max(1, y2 - y1)

        def box(rx1: float, ry1: float, rx2: float, ry2: float) -> BBox:
            bx1 = int(np.clip(x1 + rx1 * face_w, 0, image_width - 1))
            by1 = int(np.clip(y1 + ry1 * face_h, 0, image_height - 1))
            bx2 = int(np.clip(x1 + rx2 * face_w, bx1 + 1, image_width))
            by2 = int(np.clip(y1 + ry2 * face_h, by1 + 1, image_height))
            return bx1, by1, bx2, by2

        regions = {
            ElasticityRegion.GLOBAL_FACE.value: (x1, y1, x2, y2),
            ElasticityRegion.LEFT_CHEEK.value: box(0.08, 0.38, 0.45, 0.72),
            ElasticityRegion.RIGHT_CHEEK.value: box(0.55, 0.38, 0.92, 0.72),
            ElasticityRegion.UNDER_EYE_LEFT.value: box(0.12, 0.24, 0.45, 0.42),
            ElasticityRegion.UNDER_EYE_RIGHT.value: box(0.55, 0.24, 0.88, 0.42),
            ElasticityRegion.JAWLINE.value: box(0.08, 0.68, 0.92, 0.98),
            ElasticityRegion.LOWER_FACE.value: box(0.18, 0.54, 0.82, 0.96),
        }

        if self.config.use_neck_if_visible:
            neck_y1 = min(image_height - 1, y2)
            neck_y2 = min(image_height, y2 + int(0.28 * face_h))
            if neck_y2 > neck_y1 + 10:
                regions[ElasticityRegion.NECK.value] = (
                    int(np.clip(x1 + 0.28 * face_w, 0, image_width - 1)),
                    neck_y1,
                    int(np.clip(x2 - 0.28 * face_w, 1, image_width)),
                    neck_y2,
                )

        return regions

    def _bbox_from_indices(
        self,
        landmarks: List[Point2D],
        indices: Sequence[int],
        image_width: int,
        image_height: int,
        pad_ratio: float,
    ) -> BBox:
        valid_points = [
            landmarks[index]
            for index in indices
            if 0 <= index < len(landmarks)
        ]

        if not valid_points:
            return (0, 0, image_width, image_height)

        xs = np.array([p[0] for p in valid_points], dtype=np.float32)
        ys = np.array([p[1] for p in valid_points], dtype=np.float32)

        x1 = float(np.min(xs))
        x2 = float(np.max(xs))
        y1 = float(np.min(ys))
        y2 = float(np.max(ys))

        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        x1 -= pad_ratio * w
        x2 += pad_ratio * w
        y1 -= pad_ratio * h
        y2 += pad_ratio * h

        return (
            int(np.clip(x1, 0, image_width - 1)),
            int(np.clip(y1, 0, image_height - 1)),
            int(np.clip(x2, 1, image_width)),
            int(np.clip(y2, 1, image_height)),
        )

    def _sanitize_bboxes(
        self,
        bboxes: Mapping[str, BBox],
        image_width: int,
        image_height: int,
    ) -> Dict[str, BBox]:
        clean: Dict[str, BBox] = {}

        for region_name, bbox in bboxes.items():
            if region_name not in SUPPORTED_REGION_NAMES:
                continue

            x1, y1, x2, y2 = bbox

            x1 = int(np.clip(x1, 0, image_width - 1))
            y1 = int(np.clip(y1, 0, image_height - 1))
            x2 = int(np.clip(x2, x1 + 1, image_width))
            y2 = int(np.clip(y2, y1 + 1, image_height))

            area = (x2 - x1) * (y2 - y1)

            if area < self.config.min_region_area_px:
                logger.warning("Skipping tiny region bbox: %s area=%d", region_name, area)
                continue

            clean[region_name] = (x1, y1, x2, y2)

        return clean

    # -------------------------------------------------------------------------
    # Region analysis
    # -------------------------------------------------------------------------

    def _estimate_region_indicators(
        self,
        gray: ImageArray,
        original_gray: ImageArray,
        region_bboxes: Mapping[str, BBox],
        region_masks: Mapping[str, MaskArray],
        landmarks: Optional[List[Point2D]],
        landmark_report: LandmarkReport,
    ) -> Dict[str, RegionElasticityIndicators]:

        indicators: Dict[str, RegionElasticityIndicators] = {}

        for region_name, bbox in region_bboxes.items():
            try:
                x1, y1, x2, y2 = bbox

                patch = gray[y1:y2, x1:x2]
                original_patch = original_gray[y1:y2, x1:x2]

                if patch.size == 0:
                    continue

                local_mask: Optional[MaskArray] = None
                if region_name in region_masks:
                    local_mask = region_masks[region_name][y1:y2, x1:x2]

                texture_score, texture_debug = self._texture_smoothness_score(patch, local_mask)
                line_density_score, line_debug = self._line_density_score(patch, local_mask)
                shadow_score = self._shadow_fold_proxy_score(original_patch, local_mask)
                edge_direction_score = self._edge_direction_consistency_score(patch, local_mask)
                jawline_edge_score = self._jawline_definition_score(
                    patch=patch,
                    mask=local_mask,
                    region_name=region_name,
                    edge_direction_score=edge_direction_score,
                )

                sagging_score = self._region_sagging_indicator_score(
                    region_name=region_name,
                    texture_smoothness_score=texture_score,
                    line_density_score=line_density_score,
                    shadow_fold_proxy_score=shadow_score,
                    jawline_edge_definition_score=jawline_edge_score,
                    landmarks=landmarks,
                    landmark_report=landmark_report,
                    bbox=bbox,
                )

                firmness_score = self._region_firmness_score(
                    region_name=region_name,
                    texture_smoothness_score=texture_score,
                    line_density_score=line_density_score,
                    sagging_indicator_score=sagging_score,
                    shadow_fold_proxy_score=shadow_score,
                    jawline_edge_definition_score=jawline_edge_score,
                )

                confidence = self._region_confidence(
                    patch=patch,
                    original_patch=original_patch,
                    mask=local_mask,
                    landmarks=landmarks,
                    landmark_report=landmark_report,
                    region_name=region_name,
                )

                notes = self._build_region_notes(
                    region_name=region_name,
                    firmness_score=firmness_score,
                    sagging_score=sagging_score,
                    texture_score=texture_score,
                    line_density_score=line_density_score,
                    jawline_edge_score=jawline_edge_score,
                )

                debug_metrics = {
                    "texture": texture_debug,
                    "line_density": line_debug,
                    "edge_direction_consistency": edge_direction_score,
                    "region_area_px": int((x2 - x1) * (y2 - y1)),
                    "mask_used": local_mask is not None,
                }

                indicators[region_name] = RegionElasticityIndicators(
                    region=region_name,
                    bbox=[int(x1), int(y1), int(x2), int(y2)],
                    firmness_proxy_score=firmness_score,
                    sagging_indicator_score=sagging_score,
                    texture_smoothness_score=texture_score,
                    line_density_score=line_density_score,
                    shadow_fold_proxy_score=shadow_score,
                    jawline_edge_definition_score=jawline_edge_score,
                    confidence=confidence,
                    notes=notes,
                    debug_metrics=debug_metrics,
                )

            except Exception as exc:
                logger.warning("Failed elasticity analysis for region %s: %s", region_name, exc)

        return indicators

    def _texture_smoothness_score(
        self,
        patch: ImageArray,
        mask: Optional[MaskArray],
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Higher score = smoother visible texture proxy.
        """

        if patch.size == 0:
            return 0.0, {"reason": "empty_patch"}

        lap = cv2.Laplacian(patch, cv2.CV_64F)
        gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(gx ** 2 + gy ** 2)

        lap_values = self._masked_values(lap, mask)
        grad_values = self._masked_values(grad, mask)

        if lap_values.size == 0 or grad_values.size == 0:
            return 0.0, {"reason": "no_masked_values"}

        lap_var = float(np.var(lap_values))
        grad_mean = float(np.mean(grad_values))
        grad_std = float(np.std(grad_values))

        # Conservative normalization for facial texture.
        lap_component = min(lap_var / 260.0, 1.0)
        grad_component = min(grad_mean / 55.0, 1.0)
        grad_std_component = min(grad_std / 45.0, 1.0)

        roughness = (
            0.50 * lap_component
            + 0.30 * grad_component
            + 0.20 * grad_std_component
        )

        smoothness = 100.0 * (1.0 - roughness)

        debug = {
            "laplacian_variance": lap_var,
            "gradient_mean": grad_mean,
            "gradient_std": grad_std,
            "roughness_proxy": roughness * 100.0,
        }

        return self._clamp_score(smoothness), debug

    def _line_density_score(
        self,
        patch: ImageArray,
        mask: Optional[MaskArray],
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Higher score = stronger visible line density proxy.
        """

        if patch.size == 0:
            return 0.0, {"reason": "empty_patch"}

        edges = cv2.Canny(
            patch,
            self.config.canny_low_threshold,
            self.config.canny_high_threshold,
        )

        if mask is not None:
            valid = mask > 0
            valid_area = int(np.sum(valid))
            edge_count = int(np.sum((edges > 0) & valid))
        else:
            valid_area = int(patch.shape[0] * patch.shape[1])
            edge_count = int(np.sum(edges > 0))

        if valid_area <= 0:
            return 0.0, {"reason": "zero_valid_area"}

        edge_density = edge_count / float(valid_area)

        # Face line density usually remains low, so scale to useful 0-100 range.
        score = min(edge_density / 0.115, 1.0) * 100.0

        debug = {
            "edge_count": edge_count,
            "valid_area": valid_area,
            "edge_density": edge_density,
        }

        return self._clamp_score(score), debug

    def _shadow_fold_proxy_score(
        self,
        patch: ImageArray,
        mask: Optional[MaskArray],
    ) -> float:
        """
        Higher score = stronger shadow/fold-like intensity transition proxy.
        """

        if patch.size == 0:
            return 0.0

        gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)

        gx_values = self._masked_values(np.abs(gx), mask)
        gy_values = self._masked_values(np.abs(gy), mask)

        if gx_values.size == 0 or gy_values.size == 0:
            return 0.0

        vertical_transition = float(np.mean(gx_values))
        horizontal_transition = float(np.mean(gy_values))

        transition_score = min(
            (0.55 * vertical_transition + 0.45 * horizontal_transition) / 38.0,
            1.0,
        ) * 100.0

        return self._clamp_score(transition_score)

    def _edge_direction_consistency_score(
        self,
        patch: ImageArray,
        mask: Optional[MaskArray],
    ) -> float:
        if patch.size == 0:
            return 50.0

        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)

        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        angle = np.arctan2(gy, gx)

        threshold = np.percentile(magnitude, 75)

        if mask is not None:
            valid = (mask > 0) & (magnitude > threshold)
        else:
            valid = magnitude > threshold

        if int(np.sum(valid)) < 16:
            return 50.0

        selected = angle[valid]

        mean_cos = float(np.mean(np.cos(2.0 * selected)))
        mean_sin = float(np.mean(np.sin(2.0 * selected)))

        concentration = math.sqrt(mean_cos ** 2 + mean_sin ** 2)

        return self._clamp_score(concentration * 100.0)

    def _jawline_definition_score(
        self,
        patch: ImageArray,
        mask: Optional[MaskArray],
        region_name: str,
        edge_direction_score: float,
    ) -> float:
        if region_name != ElasticityRegion.JAWLINE.value:
            return 50.0

        if patch.size == 0:
            return 0.0

        edges = cv2.Canny(
            patch,
            self.config.canny_low_threshold,
            self.config.canny_high_threshold,
        )

        lower_half = edges[edges.shape[0] // 2 :, :]

        if mask is not None:
            local_mask = mask[mask.shape[0] // 2 :, :] > 0
            valid_area = int(np.sum(local_mask))
            edge_count = int(np.sum((lower_half > 0) & local_mask))
        else:
            valid_area = lower_half.shape[0] * lower_half.shape[1]
            edge_count = int(np.sum(lower_half > 0))

        if valid_area <= 0:
            return 0.0

        edge_density = edge_count / float(valid_area)
        density_score = min(edge_density / 0.10, 1.0) * 100.0

        score = 0.60 * density_score + 0.40 * edge_direction_score

        return self._clamp_score(score)

    def _region_sagging_indicator_score(
        self,
        region_name: str,
        texture_smoothness_score: float,
        line_density_score: float,
        shadow_fold_proxy_score: float,
        jawline_edge_definition_score: float,
        landmarks: Optional[List[Point2D]],
        landmark_report: LandmarkReport,
        bbox: BBox,
    ) -> float:
        """
        Higher score = stronger visible sagging/laxity proxy.
        """

        roughness = 100.0 - texture_smoothness_score

        if region_name == ElasticityRegion.JAWLINE.value:
            score = (
                0.30 * line_density_score
                + 0.25 * roughness
                + 0.25 * shadow_fold_proxy_score
                + 0.20 * (100.0 - jawline_edge_definition_score)
            )

        elif region_name in {
            ElasticityRegion.LOWER_FACE.value,
            ElasticityRegion.NECK.value,
        }:
            score = (
                0.35 * line_density_score
                + 0.30 * roughness
                + 0.35 * shadow_fold_proxy_score
            )

        elif region_name in {
            ElasticityRegion.UNDER_EYE_LEFT.value,
            ElasticityRegion.UNDER_EYE_RIGHT.value,
        }:
            score = (
                0.45 * line_density_score
                + 0.25 * roughness
                + 0.30 * shadow_fold_proxy_score
            )

        elif region_name in {
            ElasticityRegion.LEFT_CHEEK.value,
            ElasticityRegion.RIGHT_CHEEK.value,
        }:
            score = (
                0.30 * line_density_score
                + 0.40 * roughness
                + 0.30 * shadow_fold_proxy_score
            )

        else:
            score = (
                0.40 * line_density_score
                + 0.35 * roughness
                + 0.25 * shadow_fold_proxy_score
            )

        geometry_hint = self._local_geometry_sagging_hint(
            landmarks=landmarks,
            landmark_report=landmark_report,
            region_name=region_name,
            bbox=bbox,
        )

        if geometry_hint is not None:
            score = 0.80 * score + 0.20 * geometry_hint

        return self._clamp_score(score)

    def _region_firmness_score(
        self,
        region_name: str,
        texture_smoothness_score: float,
        line_density_score: float,
        sagging_indicator_score: float,
        shadow_fold_proxy_score: float,
        jawline_edge_definition_score: float,
    ) -> float:
        """
        Higher score = stronger visible firmness proxy.
        """

        if region_name == ElasticityRegion.JAWLINE.value:
            score = (
                0.25 * texture_smoothness_score
                + 0.20 * (100.0 - line_density_score)
                + 0.25 * (100.0 - sagging_indicator_score)
                + 0.30 * jawline_edge_definition_score
            )
        elif region_name in {
            ElasticityRegion.UNDER_EYE_LEFT.value,
            ElasticityRegion.UNDER_EYE_RIGHT.value,
        }:
            score = (
                0.35 * texture_smoothness_score
                + 0.25 * (100.0 - line_density_score)
                + 0.25 * (100.0 - sagging_indicator_score)
                + 0.15 * (100.0 - shadow_fold_proxy_score)
            )
        else:
            score = (
                0.42 * texture_smoothness_score
                + 0.23 * (100.0 - line_density_score)
                + 0.25 * (100.0 - sagging_indicator_score)
                + 0.10 * (100.0 - shadow_fold_proxy_score)
            )

        return self._clamp_score(score)

    # -------------------------------------------------------------------------
    # Geometry metrics
    # -------------------------------------------------------------------------

    def _estimate_geometry_metrics(
        self,
        landmarks: Optional[List[Point2D]],
        landmark_report: LandmarkReport,
    ) -> Dict[str, Any]:
        if not landmarks or not landmark_report.usable_for_geometry:
            return {
                "available": False,
                "face_aspect_ratio_score": 50.0,
                "lower_face_heaviness_score": 50.0,
                "jawline_geometry_score": 50.0,
                "geometry_elasticity_score": 50.0,
            }

        points = np.array(landmarks, dtype=np.float32)
        xs = points[:, 0]
        ys = points[:, 1]

        x_min, x_max = np.percentile(xs, [2, 98])
        y_min, y_max = np.percentile(ys, [2, 98])

        face_w = max(float(x_max - x_min), 1.0)
        face_h = max(float(y_max - y_min), 1.0)

        face_aspect = face_h / face_w

        upper_mask = ys < y_min + 0.42 * face_h
        mid_mask = (ys >= y_min + 0.42 * face_h) & (ys <= y_min + 0.66 * face_h)
        lower_mask = ys > y_min + 0.66 * face_h
        jaw_mask = ys > y_min + 0.78 * face_h

        upper_width = self._robust_width(xs[upper_mask])
        mid_width = self._robust_width(xs[mid_mask])
        lower_width = self._robust_width(xs[lower_mask])
        jaw_width = self._robust_width(xs[jaw_mask])

        lower_to_mid_ratio = lower_width / max(mid_width, 1.0)
        jaw_to_face_ratio = jaw_width / max(face_w, 1.0)

        # These are visual proxy heuristics, not medical norms.
        face_aspect_score = self._clamp_score(100.0 - abs(face_aspect - 1.35) * 42.0)

        lower_face_heaviness_score = self._clamp_score(
            self._scale_range(lower_to_mid_ratio, 0.65, 1.05, 10.0, 100.0)
        )

        jawline_geometry_score = self._clamp_score(
            100.0 - abs(jaw_to_face_ratio - 0.62) * 125.0
        )

        geometry_elasticity_score = self._clamp_score(
            0.35 * face_aspect_score
            + 0.30 * (100.0 - lower_face_heaviness_score)
            + 0.35 * jawline_geometry_score
        )

        return {
            "available": True,
            "face_aspect_ratio": face_aspect,
            "lower_to_mid_width_ratio": lower_to_mid_ratio,
            "jaw_to_face_width_ratio": jaw_to_face_ratio,
            "upper_width": upper_width,
            "mid_width": mid_width,
            "lower_width": lower_width,
            "jaw_width": jaw_width,
            "face_aspect_ratio_score": face_aspect_score,
            "lower_face_heaviness_score": lower_face_heaviness_score,
            "jawline_geometry_score": jawline_geometry_score,
            "geometry_elasticity_score": geometry_elasticity_score,
        }

    def _local_geometry_sagging_hint(
        self,
        landmarks: Optional[List[Point2D]],
        landmark_report: LandmarkReport,
        region_name: str,
        bbox: BBox,
    ) -> Optional[float]:
        if not landmarks or not landmark_report.usable_for_geometry:
            return None

        if not landmark_report.face_bbox:
            return None

        _, face_y1, _, face_y2 = landmark_report.face_bbox
        face_h = max(1.0, float(face_y2 - face_y1))

        _, region_y1, _, region_y2 = bbox
        region_center_y = (region_y1 + region_y2) / 2.0

        normalized_y = (region_center_y - face_y1) / face_h

        if region_name in {
            ElasticityRegion.JAWLINE.value,
            ElasticityRegion.LOWER_FACE.value,
            ElasticityRegion.NECK.value,
        }:
            return self._clamp_score((normalized_y - 0.58) * 125.0)

        if region_name in {
            ElasticityRegion.UNDER_EYE_LEFT.value,
            ElasticityRegion.UNDER_EYE_RIGHT.value,
        }:
            return self._clamp_score(abs(normalized_y - 0.32) * 85.0)

        return None

    # -------------------------------------------------------------------------
    # External wrinkle / fine-line integration
    # -------------------------------------------------------------------------

    def _extract_external_line_penalty(
        self,
        wrinkle_metrics: Optional[Mapping[str, Any]],
        fine_line_metrics: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """
        Converts wrinkle/fine-line module outputs into a 0-100 penalty proxy.

        Higher penalty means stronger line/aging texture evidence.
        """

        values: List[float] = []
        sources: List[str] = []

        if wrinkle_metrics:
            candidate_keys = [
                "wrinkle_score",
                "wrinkle_density",
                "wrinkle_severity_score",
                "overall_wrinkle_score",
            ]

            for key in candidate_keys:
                value = wrinkle_metrics.get(key)
                if isinstance(value, (int, float)):
                    values.append(float(value))
                    sources.append(f"wrinkle_metrics.{key}")

            count = wrinkle_metrics.get("wrinkle_count")
            if isinstance(count, (int, float)):
                values.append(min(float(count) * 4.0, 100.0))
                sources.append("wrinkle_metrics.wrinkle_count")

            affected = wrinkle_metrics.get("affected_facial_regions")
            if isinstance(affected, Sequence) and not isinstance(affected, (str, bytes)):
                values.append(min(len(affected) * 12.0, 100.0))
                sources.append("wrinkle_metrics.affected_facial_regions")

        if fine_line_metrics:
            fine_line_score = fine_line_metrics.get("fine_line_score")
            if isinstance(fine_line_score, (int, float)):
                values.append(float(fine_line_score))
                sources.append("fine_line_metrics.fine_line_score")

            skin_smoothness_score = fine_line_metrics.get("skin_smoothness_score")
            if isinstance(skin_smoothness_score, (int, float)):
                values.append(100.0 - float(skin_smoothness_score))
                sources.append("fine_line_metrics.skin_smoothness_score")

        if not values:
            return {
                "available": False,
                "penalty_score": 35.0,
                "sources": [],
            }

        penalty = self._clamp_score(float(np.mean(values)))

        return {
            "available": True,
            "penalty_score": penalty,
            "sources": sources,
        }

    # -------------------------------------------------------------------------
    # Future deep model hooks
    # -------------------------------------------------------------------------

    def _initialize_deep_model_hook(self) -> None:
        """
        Placeholder for future deep model loading.

        Examples:
        - deep skin aging model
        - age estimator
        - facial laxity classifier
        - skin quality regression model
        """
        logger.info(
            "Deep model hook enabled, but no deep model is loaded yet. model_name=%s",
            self.config.deep_model_name,
        )
        self._deep_model = None

    def _run_deep_model_hook(
        self,
        image: ImageArray,
        landmarks: Optional[List[Point2D]],
        age_estimation: Optional[Mapping[str, Any]],
    ) -> Optional[float]:
        """
        Future integration hook.

        Accepts optional external age/deep-aging result.
        Returns elasticity score 0-100 if available.
        """

        if age_estimation:
            elasticity_score = age_estimation.get("elasticity_score")
            if isinstance(elasticity_score, (int, float)):
                return self._clamp_score(float(elasticity_score))

            aging_score = age_estimation.get("aging_score")
            if isinstance(aging_score, (int, float)):
                return self._clamp_score(100.0 - float(aging_score))

            apparent_age_gap = age_estimation.get("apparent_age_gap")
            if isinstance(apparent_age_gap, (int, float)):
                # Positive apparent_age_gap means looks older than baseline.
                return self._clamp_score(70.0 - float(apparent_age_gap) * 2.5)

        if not self.config.enable_deep_model_hook or self._deep_model is None:
            return None

        # Future:
        # preprocessed = self._preprocess_for_deep_model(image, landmarks)
        # prediction = self._deep_model.predict(preprocessed)
        # return float(prediction["elasticity_score"])

        return None

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------

    def _aggregate_scores(
        self,
        region_indicators: Mapping[str, RegionElasticityIndicators],
        geometry_metrics: Mapping[str, Any],
        external_line_penalty: Mapping[str, Any],
        deep_model_score: Optional[float],
        image_quality_report: ImageQualityReport,
        landmark_report: LandmarkReport,
        warnings: List[str],
        request_id: Optional[str],
        original_shape: Tuple[int, ...],
        processed_shape: Tuple[int, ...],
        processing_time_ms: float,
    ) -> ElasticityAnalysisResult:

        region_json = {
            region: indicator.to_json(include_debug_metrics=self.config.include_debug_metrics)
            for region, indicator in region_indicators.items()
        }

        firmness_values = [r.firmness_proxy_score for r in region_indicators.values()]
        sagging_values = [r.sagging_indicator_score for r in region_indicators.values()]
        confidence_values = [r.confidence for r in region_indicators.values()]

        global_firmness = self._safe_mean(firmness_values, default=50.0)
        global_sagging = self._safe_mean(sagging_values, default=50.0)

        cheek_firmness = self._safe_mean(
            [
                region_indicators.get(ElasticityRegion.LEFT_CHEEK.value).firmness_proxy_score
                if region_indicators.get(ElasticityRegion.LEFT_CHEEK.value)
                else None,
                region_indicators.get(ElasticityRegion.RIGHT_CHEEK.value).firmness_proxy_score
                if region_indicators.get(ElasticityRegion.RIGHT_CHEEK.value)
                else None,
            ],
            default=global_firmness,
        )

        under_eye_laxity = self._safe_mean(
            [
                region_indicators.get(ElasticityRegion.UNDER_EYE_LEFT.value).sagging_indicator_score
                if region_indicators.get(ElasticityRegion.UNDER_EYE_LEFT.value)
                else None,
                region_indicators.get(ElasticityRegion.UNDER_EYE_RIGHT.value).sagging_indicator_score
                if region_indicators.get(ElasticityRegion.UNDER_EYE_RIGHT.value)
                else None,
            ],
            default=global_sagging,
        )

        jawline_region = region_indicators.get(ElasticityRegion.JAWLINE.value)

        if jawline_region:
            jawline_definition = jawline_region.jawline_edge_definition_score
        else:
            jawline_definition = float(geometry_metrics.get("jawline_geometry_score", 50.0))

        geometry_score = float(geometry_metrics.get("geometry_elasticity_score", 50.0))
        texture_score = global_firmness
        line_adjusted_score = 100.0 - float(external_line_penalty.get("penalty_score", 35.0))
        consistency_score = self._region_consistency_score(region_indicators)

        jawline_score = jawline_definition

        raw_weight_sum = (
            self.config.geometry_weight
            + self.config.texture_weight
            + self.config.wrinkle_fine_line_weight
            + self.config.region_consistency_weight
            + self.config.jawline_weight
        )

        base_score = (
            self.config.geometry_weight * geometry_score
            + self.config.texture_weight * texture_score
            + self.config.wrinkle_fine_line_weight * line_adjusted_score
            + self.config.region_consistency_weight * consistency_score
            + self.config.jawline_weight * jawline_score
        ) / raw_weight_sum

        if deep_model_score is not None:
            blend = self._clamp_score(self.config.deep_model_blend_weight) / 100.0
            # deep_model_blend_weight is configured like 0.25 by default, so handle both forms.
            if self.config.deep_model_blend_weight <= 1.0:
                blend = self.config.deep_model_blend_weight
            base_score = (1.0 - blend) * base_score + blend * deep_model_score

        # Reduce confidence/score slightly for poor image quality, not too aggressively.
        if image_quality_report.quality_level == InputQualityLevel.POOR.value:
            base_score = 0.90 * base_score + 0.10 * 50.0
        elif image_quality_report.quality_level == InputQualityLevel.FAIR.value:
            base_score = 0.96 * base_score + 0.04 * 50.0

        elasticity_score = self._clamp_score(base_score)

        confidence_score = self._estimate_global_confidence(
            region_confidence_values=confidence_values,
            image_quality_report=image_quality_report,
            landmark_report=landmark_report,
            external_line_penalty=external_line_penalty,
            deep_model_score=deep_model_score,
        )

        confidence_level = self._confidence_level(confidence_score)

        explanation = self._build_explanation(
            elasticity_score=elasticity_score,
            global_firmness=global_firmness,
            global_sagging=global_sagging,
            cheek_firmness=cheek_firmness,
            under_eye_laxity=under_eye_laxity,
            jawline_definition=jawline_definition,
            confidence_level=confidence_level,
            image_quality_level=image_quality_report.quality_level,
            landmark_report=landmark_report,
        )

        metadata: Dict[str, Any] = {
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "request_id": request_id,
            "analysis_type": "AI-estimated visual elasticity proxy",
            "clinical_diagnosis": False,
            "processing_time_ms": processing_time_ms,
            "original_image_shape": list(original_shape[:2]),
            "processed_image_shape": list(processed_shape[:2]),
            "geometry_metrics": geometry_metrics,
            "external_line_penalty": external_line_penalty,
            "deep_model_score_used": deep_model_score is not None,
            "score_components": {
                "geometry_score": geometry_score,
                "texture_score": texture_score,
                "line_adjusted_score": line_adjusted_score,
                "region_consistency_score": consistency_score,
                "jawline_score": jawline_score,
            },
        }

        return ElasticityAnalysisResult(
            elasticity_score=elasticity_score,
            confidence_score=confidence_score,
            confidence_level=confidence_level,
            skin_firmness_proxy_score=global_firmness,
            sagging_indicator_score=global_sagging,
            cheek_firmness_proxy_score=cheek_firmness,
            under_eye_laxity_proxy_score=under_eye_laxity,
            jawline_definition_proxy_score=jawline_definition,
            region_wise_elasticity_indicators=region_json,
            explanation=explanation,
            warnings=warnings,
            image_quality=image_quality_report.to_json(),
            landmark_report=landmark_report.to_json(),
            metadata=metadata,
        )

    def _estimate_global_confidence(
        self,
        region_confidence_values: Sequence[float],
        image_quality_report: ImageQualityReport,
        landmark_report: LandmarkReport,
        external_line_penalty: Mapping[str, Any],
        deep_model_score: Optional[float],
    ) -> float:
        region_conf = self._safe_mean(region_confidence_values, default=45.0)

        landmark_bonus = 0.0
        if landmark_report.usable_for_mediapipe_regions:
            landmark_bonus = 18.0
        elif landmark_report.usable_for_geometry:
            landmark_bonus = 10.0

        external_bonus = 7.0 if external_line_penalty.get("available") else 0.0
        deep_bonus = 8.0 if deep_model_score is not None else 0.0

        quality_component = image_quality_report.quality_score * 0.30
        region_component = region_conf * 0.45

        confidence = region_component + quality_component + landmark_bonus + external_bonus + deep_bonus

        return self._clamp_score(confidence)

    def _region_consistency_score(
        self,
        region_indicators: Mapping[str, RegionElasticityIndicators],
    ) -> float:
        selected = [
            indicator.firmness_proxy_score
            for region, indicator in region_indicators.items()
            if region != ElasticityRegion.NECK.value
        ]

        if len(selected) < 2:
            return 60.0

        std = float(np.std(selected))

        return self._clamp_score(100.0 - std * 1.35)

    def _confidence_level(self, confidence_score: float) -> str:
        if confidence_score >= 75.0:
            return ConfidenceLevel.HIGH.value
        if confidence_score >= 50.0:
            return ConfidenceLevel.MEDIUM.value
        return ConfidenceLevel.LOW.value

    def _build_explanation(
        self,
        elasticity_score: float,
        global_firmness: float,
        global_sagging: float,
        cheek_firmness: float,
        under_eye_laxity: float,
        jawline_definition: float,
        confidence_level: str,
        image_quality_level: str,
        landmark_report: LandmarkReport,
    ) -> str:
        if elasticity_score >= 75:
            summary = "The image shows stronger visible firmness and skin-definition proxy indicators."
        elif elasticity_score >= 50:
            summary = "The image shows moderate visible firmness proxy indicators with some texture or laxity cues."
        else:
            summary = "The image shows lower visible firmness proxy indicators with stronger texture, line, or laxity cues."

        landmark_note = (
            "Dense face landmarks were available for region and geometry estimation."
            if landmark_report.usable_for_mediapipe_regions
            else "Limited or generic landmark information was used, so geometry confidence is reduced."
            if landmark_report.usable_for_geometry
            else "No reliable face landmarks were available, so region placement used fallback heuristics."
        )

        return (
            f"{summary} "
            f"Skin firmness proxy is {global_firmness:.1f}/100, "
            f"visible sagging/laxity indicator is {global_sagging:.1f}/100, "
            f"cheek firmness proxy is {cheek_firmness:.1f}/100, "
            f"under-eye laxity proxy is {under_eye_laxity:.1f}/100, and "
            f"jawline definition proxy is {jawline_definition:.1f}/100. "
            f"Input image quality is {image_quality_level}. "
            f"{landmark_note} "
            f"Overall confidence is {confidence_level}. "
            "This is an AI-estimated visual proxy, not a clinical diagnosis."
        )

    # -------------------------------------------------------------------------
    # Notes / confidence
    # -------------------------------------------------------------------------

    def _region_confidence(
        self,
        patch: ImageArray,
        original_patch: ImageArray,
        mask: Optional[MaskArray],
        landmarks: Optional[List[Point2D]],
        landmark_report: LandmarkReport,
        region_name: str,
    ) -> float:
        if patch.size == 0:
            return 0.0

        area = patch.shape[0] * patch.shape[1]
        area_score = min(area / 9000.0, 1.0) * 25.0

        contrast = float(np.std(original_patch))
        contrast_score = min(contrast / 45.0, 1.0) * 20.0

        sharpness = float(cv2.Laplacian(original_patch, cv2.CV_64F).var())
        sharpness_score = min(sharpness / 120.0, 1.0) * 20.0

        mask_score = 15.0 if mask is not None and np.sum(mask > 0) > 0 else 5.0

        landmark_score = 0.0
        if landmark_report.usable_for_mediapipe_regions:
            landmark_score = 15.0
        elif landmark_report.usable_for_geometry:
            landmark_score = 8.0
        else:
            landmark_score = 2.0

        region_validity_score = 5.0 if region_name in SUPPORTED_REGION_NAMES else 0.0

        return self._clamp_score(
            area_score
            + contrast_score
            + sharpness_score
            + mask_score
            + landmark_score
            + region_validity_score
        )

    def _build_region_notes(
        self,
        region_name: str,
        firmness_score: float,
        sagging_score: float,
        texture_score: float,
        line_density_score: float,
        jawline_edge_score: float,
    ) -> List[str]:
        notes: List[str] = []

        if firmness_score >= 75:
            notes.append("Stronger visible firmness proxy in this region.")
        elif firmness_score < 45:
            notes.append("Lower visible firmness proxy in this region.")

        if sagging_score >= 65:
            notes.append("Visible laxity/sagging proxy cues are stronger in this region.")
        elif sagging_score <= 30:
            notes.append("Visible laxity/sagging proxy cues are limited in this region.")

        if texture_score < 45:
            notes.append("Texture roughness may be reducing the firmness proxy.")

        if line_density_score > 60:
            notes.append("Visible line density is elevated in this region.")

        if region_name == ElasticityRegion.JAWLINE.value:
            if jawline_edge_score >= 70:
                notes.append("Jawline edge definition appears relatively strong.")
            elif jawline_edge_score < 45:
                notes.append("Jawline edge definition appears less distinct.")

        if region_name in {
            ElasticityRegion.UNDER_EYE_LEFT.value,
            ElasticityRegion.UNDER_EYE_RIGHT.value,
        } and sagging_score >= 55:
            notes.append("Under-eye laxity proxy cues detected.")

        if not notes:
            notes.append("No strong visible elasticity concern proxy detected in this region.")

        return notes

    # -------------------------------------------------------------------------
    # Generic helpers
    # -------------------------------------------------------------------------

    def _masked_values(
        self,
        values: ImageArray,
        mask: Optional[MaskArray],
    ) -> np.ndarray:
        if mask is None:
            return values.reshape(-1)

        if mask.shape[:2] != values.shape[:2]:
            mask = cv2.resize(mask, (values.shape[1], values.shape[0]), interpolation=cv2.INTER_NEAREST)

        selected = values[mask > 0]

        if selected.size == 0:
            return np.array([], dtype=values.dtype)

        return selected.reshape(-1)

    def _robust_width(self, values: np.ndarray) -> float:
        if values.size < 2:
            return 1.0
        return float(np.percentile(values, 95) - np.percentile(values, 5))

    def _safe_mean(
        self,
        values: Sequence[Optional[float]],
        default: float,
    ) -> float:
        clean: List[float] = []

        for value in values:
            if value is None:
                continue

            numeric = float(value)

            if math.isfinite(numeric):
                clean.append(numeric)

        if not clean:
            return float(default)

        return float(np.mean(clean))

    def _scale_range(
        self,
        value: float,
        old_min: float,
        old_max: float,
        new_min: float,
        new_max: float,
    ) -> float:
        if old_max == old_min:
            return new_min

        ratio = (value - old_min) / (old_max - old_min)
        ratio = float(np.clip(ratio, 0.0, 1.0))

        return new_min + ratio * (new_max - new_min)

    def _clamp_score(self, value: float) -> float:
        if not math.isfinite(float(value)):
            return 0.0

        if not self.config.clamp_scores:
            return float(value)

        return float(np.clip(value, 0.0, 100.0))

    def _error_response(
        self,
        error_message: str,
        request_id: Optional[str],
        processing_time_ms: float,
    ) -> Dict[str, Any]:
        return {
            "elasticity_score": 0.0,
            "confidence_score": 0.0,
            "confidence_level": ConfidenceLevel.LOW.value,

            "skin_firmness_proxy_score": 0.0,
            "sagging_indicator_score": 0.0,
            "cheek_firmness_proxy_score": 0.0,
            "under_eye_laxity_proxy_score": 0.0,
            "jawline_definition_proxy_score": 0.0,

            "region_wise_elasticity_indicators": {},

            "explanation": (
                "Elasticity proxy estimation could not be completed. "
                "This output is not a clinical diagnosis."
            ),
            "warnings": [error_message],
            "image_quality": {},
            "landmark_report": {
                "source": LandmarkSource.NONE.value,
                "count": 0,
                "usable_for_geometry": False,
                "usable_for_mediapipe_regions": False,
                "face_bbox": None,
            },
            "metadata": {
                "module": MODULE_NAME,
                "module_version": MODULE_VERSION,
                "request_id": request_id,
                "analysis_type": "AI-estimated visual elasticity proxy",
                "clinical_diagnosis": False,
                "processing_time_ms": _round_float(processing_time_ms),
                "error": True,
                "error_message": error_message,
            },
            "disclaimer": DISCLAIMER,
        }


# =============================================================================
# JSON helpers
# =============================================================================

def _round_float(value: Any, digits: int = 4) -> Any:
    if isinstance(value, (float, int, np.floating, np.integer)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return 0.0
        return round(numeric, digits)

    return value


def _json_safe(value: Any) -> Any:
    """
    Recursively convert NumPy / non-JSON-native values into JSON-safe values.
    """

    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_json_safe(v) for v in value]

    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return 0.0
        return numeric

    if isinstance(value, float):
        if not math.isfinite(value):
            return 0.0
        return value

    if isinstance(value, (str, int, bool)) or value is None:
        return value

    return str(value)
