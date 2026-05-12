"""
wrinkle_detector.py
===================

Production-grade wrinkle indicator detector for an AI dermatology platform.

Purpose
-------
Detect visible wrinkle-like line indicators and wrinkle-prone regions from
face / skin images using a classical CV-first pipeline with hooks for future
deep-learning segmentation models.

Important Safety Note
---------------------
This module does NOT provide medical diagnosis.
All outputs are AI-estimated visual proxies only.

Output terminology intentionally uses:
"AI-estimated wrinkle indicators"

Core Features
-------------
- Accepts OpenCV / NumPy images.
- Optional face bbox.
- Optional facial landmarks.
- Optional skin mask.
- Optional exclusion masks.
- Optional external region map.
- Classical CV pipeline:
    - grayscale conversion
    - CLAHE
    - Canny edges
    - Gabor filter bank
    - Hessian-style line response
    - morphology filtering
- Region-wise wrinkle indicator scoring:
    - forehead wrinkles
    - crow's feet
    - nasolabial folds
    - smile lines
    - under-eye lines
    - neck lines if visible
- Image quality checks:
    - brightness
    - blur/sharpness
    - contrast
    - usable image score
- Background / hair / eyebrow / lips exclusion heuristics.
- MediaPipe FaceMesh support if available.
- Future deep model integration hook.
- JSON-safe FastAPI output.
- Optional base64 mask output.
- Optional visualization overlay output.

Recommended Dependencies
------------------------
pip install opencv-python numpy

Optional:
pip install mediapipe

Author:
AI Dermatology Platform
"""

from __future__ import annotations

import base64
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional, Protocol

import cv2
import numpy as np


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)


# =============================================================================
# Enums / Protocols
# =============================================================================

class WrinkleRegion(str, Enum):
    FOREHEAD = "forehead"
    CROWS_FEET_LEFT = "crows_feet_left"
    CROWS_FEET_RIGHT = "crows_feet_right"
    NASOLABIAL_LEFT = "nasolabial_left"
    NASOLABIAL_RIGHT = "nasolabial_right"
    SMILE_LINES = "smile_lines"
    UNDER_EYE_LEFT = "under_eye_left"
    UNDER_EYE_RIGHT = "under_eye_right"
    NECK_LINES = "neck_lines"


class ImageQualityStatus(str, Enum):
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    REJECTED = "rejected"


class WrinkleSeverityLabel(str, Enum):
    NONE_VISIBLE = "none_visible"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class DeepWrinkleModel(Protocol):
    """
    Future model interface.

    Any future PyTorch / ONNX / TensorRT wrinkle segmentation model can implement:

        predict_mask(image: np.ndarray) -> np.ndarray

    Expected return:
        2D uint8 mask with values 0-255.
    """

    def predict_mask(self, image: np.ndarray) -> np.ndarray:
        ...


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass
class WrinkleDetectorConfig:
    """
    Configuration for WrinkleDetector.
    """

    # Input validation
    min_image_size: int = 160
    max_image_side: int = 2048

    # Quality thresholds
    reject_poor_quality: bool = False
    min_quality_score: float = 0.25
    min_brightness: float = 35.0
    max_brightness: float = 235.0
    min_sharpness: float = 30.0
    min_contrast: float = 12.0

    # Preprocessing
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    denoise_before_edges: bool = True

    # Canny
    canny_threshold1: int = 35
    canny_threshold2: int = 115

    # Gabor
    gabor_kernel_size: int = 21
    gabor_sigma: float = 4.0
    gabor_lambda: float = 9.0
    gabor_gamma: float = 0.45
    gabor_orientations: int = 12

    # Component filtering
    min_component_area: int = 10
    min_component_length: int = 8
    max_component_thickness: int = 14
    min_component_aspect_ratio: float = 1.45

    # Region scoring
    region_confidence_threshold: float = 0.16
    max_expected_components_per_region: int = 18

    # Optional systems
    use_mediapipe_landmarks: bool = True
    enable_deep_model_fusion: bool = False

    # Output
    return_mask_base64: bool = False
    return_overlay_base64: bool = False
    return_debug: bool = False

    # Safety text
    terminology: str = "AI-estimated wrinkle indicators"


@dataclass
class ImageQualityReport:
    brightness: float
    sharpness: float
    contrast: float
    quality_score: float
    status: str
    warnings: list[str] = field(default_factory=list)
    rejected: bool = False


@dataclass
class RegionMetric:
    region: str
    bbox: list[int]
    confidence: float
    severity_label: str
    wrinkle_count: int
    wrinkle_pixel_area: int
    density: float
    explanation: str


@dataclass
class WrinkleDetectionResult:
    success: bool
    message: str
    terminology: str
    is_medical_diagnosis: bool
    confidence: float
    wrinkle_indicator_score: float
    wrinkle_count: int
    affected_regions: list[str]
    region_metrics: list[dict[str, Any]]
    region_scores: dict[str, float]
    quality: dict[str, Any]
    wrinkle_mask: Optional[str]
    overlay_image: Optional[str]
    explanation: str
    processing_ms: float
    debug: Optional[dict[str, Any]]


# =============================================================================
# Main Detector
# =============================================================================

class WrinkleDetector:
    """
    Production-oriented wrinkle indicator detector.

    This detector is intentionally classical-CV first and model-ready.

    Recommended use in pipeline:
        face detection -> face crop -> skin segmentation -> wrinkle detector

    You can pass:
        - image only
        - image + face_bbox
        - image + landmarks
        - image + skin_mask
        - image + exclusion_masks
        - image + region_map

    Output is JSON-safe and suitable for FastAPI responses.
    """

    def __init__(
        self,
        config: Optional[WrinkleDetectorConfig] = None,
        deep_model: Optional[DeepWrinkleModel] = None,
    ) -> None:
        self.config = config or WrinkleDetectorConfig()
        self.deep_model = deep_model
        self._mp_face_mesh: Any = None

        if self.config.use_mediapipe_landmarks:
            self._init_mediapipe()

        logger.info("WrinkleDetector initialized with config=%s", self.config)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def detect(
        self,
        image: np.ndarray,
        face_bbox: Optional[list[int]] = None,
        landmarks: Optional[list[tuple[int, int]]] = None,
        skin_mask: Optional[np.ndarray] = None,
        exclusion_masks: Optional[dict[str, np.ndarray]] = None,
        region_map: Optional[dict[str, list[int]]] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Detect AI-estimated wrinkle indicators.

        Args:
            image:
                OpenCV image as NumPy array. BGR, RGB, or grayscale accepted.
            face_bbox:
                Optional [x1, y1, x2, y2] face bounding box.
            landmarks:
                Optional facial landmarks as [(x, y), ...].
                If not provided, MediaPipe FaceMesh is attempted when enabled.
            skin_mask:
                Optional 2D uint8 skin mask. White=skin, black=ignore.
            exclusion_masks:
                Optional dict of masks to exclude, e.g.
                {
                    "hair": mask,
                    "lips": mask,
                    "eyes": mask,
                    "background": mask
                }
            region_map:
                Optional custom facial region boxes:
                {
                    "forehead": [x1, y1, x2, y2],
                    ...
                }
            request_id:
                Optional request ID for logs.

        Returns:
            JSON-safe dict.
        """

        started = time.perf_counter()

        try:
            logger.info("Starting wrinkle detection. request_id=%s", request_id)

            image = self._validate_and_prepare_image(image)
            original_shape = list(image.shape)

            if face_bbox is not None:
                image, crop_offset = self._crop_bbox(image, face_bbox)
            else:
                crop_offset = (0, 0)

            image = self._resize_if_needed(image)

            quality = self._assess_quality(image)

            if self.config.reject_poor_quality and quality.quality_score < self.config.min_quality_score:
                return self._quality_rejection_result(
                    quality=quality,
                    started=started,
                    request_id=request_id,
                )

            gray = self._to_gray(image)
            enhanced = self._apply_clahe(gray)

            if self.config.denoise_before_edges:
                enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)

            if skin_mask is None:
                skin_mask_local = self._estimate_skin_mask(image)
            else:
                skin_mask_local = self._prepare_external_mask(skin_mask, image.shape[:2])

            if landmarks is None:
                landmarks = self._detect_landmarks(image)

            regions = self._resolve_regions(
                image=image,
                landmarks=landmarks,
                region_map=region_map,
            )

            exclusion_mask = self._build_exclusion_mask(
                image=image,
                skin_mask=skin_mask_local,
                exclusion_masks=exclusion_masks,
            )

            canny_mask = self._canny_edges(enhanced)
            gabor_mask = self._gabor_response(enhanced)
            hessian_mask = self._hessian_response(enhanced)

            classical_mask = self._combine_feature_masks(
                canny_mask=canny_mask,
                gabor_mask=gabor_mask,
                hessian_mask=hessian_mask,
            )

            classical_mask = cv2.bitwise_and(classical_mask, skin_mask_local)
            classical_mask = cv2.bitwise_and(classical_mask, cv2.bitwise_not(exclusion_mask))
            classical_mask = self._filter_line_components(classical_mask)

            final_mask = classical_mask

            if self.config.enable_deep_model_fusion and self.deep_model is not None:
                deep_mask = self._safe_deep_model_mask(image)
                final_mask = self._fuse_classical_and_deep_masks(classical_mask, deep_mask)

            region_metrics, region_scores = self._score_regions(
                wrinkle_mask=final_mask,
                regions=regions,
                quality_score=quality.quality_score,
                offset=crop_offset,
            )

            affected_regions = [
                metric.region
                for metric in region_metrics
                if metric.confidence >= self.config.region_confidence_threshold
            ]

            wrinkle_count = int(sum(metric.wrinkle_count for metric in region_metrics))
            global_confidence = self._compute_global_confidence(
                region_scores=region_scores,
                wrinkle_count=wrinkle_count,
                quality_score=quality.quality_score,
            )

            wrinkle_indicator_score = self._compute_wrinkle_indicator_score(
                region_scores=region_scores,
                wrinkle_count=wrinkle_count,
                quality_score=quality.quality_score,
            )

            mask_payload = (
                self._encode_png_base64(final_mask)
                if self.config.return_mask_base64
                else None
            )

            overlay_payload = (
                self._create_overlay_base64(image, final_mask, region_metrics)
                if self.config.return_overlay_base64
                else None
            )

            processing_ms = round((time.perf_counter() - started) * 1000.0, 3)

            explanation = self._build_explanation(
                wrinkle_indicator_score=wrinkle_indicator_score,
                affected_regions=affected_regions,
                quality=quality,
                wrinkle_count=wrinkle_count,
            )

            debug_payload = None
            if self.config.return_debug:
                debug_payload = {
                    "request_id": request_id,
                    "original_shape": original_shape,
                    "processed_shape": list(image.shape),
                    "crop_offset": list(crop_offset),
                    "face_bbox_used": face_bbox,
                    "landmarks_used": landmarks is not None,
                    "custom_region_map_used": region_map is not None,
                    "external_skin_mask_used": skin_mask is not None,
                    "exclusion_masks_used": list(exclusion_masks.keys()) if exclusion_masks else [],
                    "skin_pixels": int(np.count_nonzero(skin_mask_local)),
                    "excluded_pixels": int(np.count_nonzero(exclusion_mask)),
                    "canny_pixels": int(np.count_nonzero(canny_mask)),
                    "gabor_pixels": int(np.count_nonzero(gabor_mask)),
                    "hessian_pixels": int(np.count_nonzero(hessian_mask)),
                    "final_mask_pixels": int(np.count_nonzero(final_mask)),
                }

            result = WrinkleDetectionResult(
                success=True,
                message="AI-estimated wrinkle indicators analyzed successfully.",
                terminology=self.config.terminology,
                is_medical_diagnosis=False,
                confidence=round(float(global_confidence), 4),
                wrinkle_indicator_score=round(float(wrinkle_indicator_score), 2),
                wrinkle_count=wrinkle_count,
                affected_regions=affected_regions,
                region_metrics=[asdict(metric) for metric in region_metrics],
                region_scores={
                    key: round(float(value), 4)
                    for key, value in region_scores.items()
                },
                quality=asdict(quality),
                wrinkle_mask=mask_payload,
                overlay_image=overlay_payload,
                explanation=explanation,
                processing_ms=processing_ms,
                debug=debug_payload,
            )

            return asdict(result)

        except Exception as exc:
            logger.exception("Wrinkle detection failed. request_id=%s", request_id)

            processing_ms = round((time.perf_counter() - started) * 1000.0, 3)

            return asdict(
                WrinkleDetectionResult(
                    success=False,
                    message=f"Wrinkle detection failed: {str(exc)}",
                    terminology=self.config.terminology,
                    is_medical_diagnosis=False,
                    confidence=0.0,
                    wrinkle_indicator_score=0.0,
                    wrinkle_count=0,
                    affected_regions=[],
                    region_metrics=[],
                    region_scores={},
                    quality={},
                    wrinkle_mask=None,
                    overlay_image=None,
                    explanation=(
                        "The image could not be analyzed for AI-estimated wrinkle "
                        "indicators due to an input or processing error."
                    ),
                    processing_ms=processing_ms,
                    debug={"request_id": request_id} if self.config.return_debug else None,
                )
            )

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp

            self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            logger.info("MediaPipe FaceMesh enabled for wrinkle region localization")

        except Exception as exc:
            self._mp_face_mesh = None
            logger.warning(
                "MediaPipe unavailable. Falling back to geometric regions. Error=%s",
                exc,
            )

    # -------------------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------------------

    def _validate_and_prepare_image(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("Input image is None")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array")

        if image.ndim not in (2, 3):
            raise ValueError("Input image must be grayscale or 3-channel image")

        if image.ndim == 3 and image.shape[2] not in (3, 4):
            raise ValueError("3-channel BGR/RGB or 4-channel BGRA/RGBA image expected")

        h, w = image.shape[:2]

        if h < self.config.min_image_size or w < self.config.min_image_size:
            raise ValueError(
                f"Image too small. Minimum accepted size is "
                f"{self.config.min_image_size}x{self.config.min_image_size}"
            )

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        return image.copy()

    def _resize_if_needed(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        max_side = max(h, w)

        if max_side <= self.config.max_image_side:
            return image

        scale = self.config.max_image_side / float(max_side)
        new_w = int(w * scale)
        new_h = int(h * scale)

        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _crop_bbox(
        self,
        image: np.ndarray,
        bbox: list[int],
    ) -> tuple[np.ndarray, tuple[int, int]]:
        if len(bbox) != 4:
            raise ValueError("face_bbox must be [x1, y1, x2, y2]")

        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(1, min(x2, w))
        y2 = max(1, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid face_bbox coordinates")

        return image[y1:y2, x1:x2].copy(), (x1, y1)

    def _prepare_external_mask(
        self,
        mask: np.ndarray,
        expected_shape: tuple[int, int],
    ) -> np.ndarray:
        if mask is None:
            raise ValueError("Mask is None")

        if not isinstance(mask, np.ndarray):
            raise TypeError("Mask must be a NumPy array")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        if mask.shape[:2] != expected_shape:
            mask = cv2.resize(
                mask,
                (expected_shape[1], expected_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        if mask.dtype != np.uint8:
            mask = np.clip(mask, 0, 255).astype(np.uint8)

        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return binary

    # -------------------------------------------------------------------------
    # Quality
    # -------------------------------------------------------------------------

    def _assess_quality(self, image: np.ndarray) -> ImageQualityReport:
        gray = self._to_gray(image)

        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(np.std(gray))

        warnings: list[str] = []

        brightness_centered = 1.0 - min(abs(brightness - 128.0) / 128.0, 1.0)
        sharpness_score = min(sharpness / 180.0, 1.0)
        contrast_score = min(contrast / 60.0, 1.0)

        quality_score = (
            0.35 * brightness_centered
            + 0.40 * sharpness_score
            + 0.25 * contrast_score
        )
        quality_score = float(np.clip(quality_score, 0.0, 1.0))

        if brightness < self.config.min_brightness:
            warnings.append("Image appears too dark; wrinkle indicators may be underestimated.")

        if brightness > self.config.max_brightness:
            warnings.append("Image appears overexposed; wrinkle indicators may be unreliable.")

        if sharpness < self.config.min_sharpness:
            warnings.append("Image appears blurry; fine wrinkle indicators may be missed.")

        if contrast < self.config.min_contrast:
            warnings.append("Image has low contrast; wrinkle indicator confidence may be reduced.")

        if quality_score >= 0.70:
            status = ImageQualityStatus.GOOD.value
        elif quality_score >= 0.45:
            status = ImageQualityStatus.ACCEPTABLE.value
        elif quality_score >= self.config.min_quality_score:
            status = ImageQualityStatus.POOR.value
        else:
            status = ImageQualityStatus.REJECTED.value

        return ImageQualityReport(
            brightness=round(brightness, 3),
            sharpness=round(sharpness, 3),
            contrast=round(contrast, 3),
            quality_score=round(quality_score, 4),
            status=status,
            warnings=warnings,
            rejected=status == ImageQualityStatus.REJECTED.value,
        )

    def _quality_rejection_result(
        self,
        quality: ImageQualityReport,
        started: float,
        request_id: Optional[str],
    ) -> dict[str, Any]:
        processing_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return asdict(
            WrinkleDetectionResult(
                success=False,
                message=(
                    "Image quality is too low for reliable AI-estimated wrinkle "
                    "indicator analysis."
                ),
                terminology=self.config.terminology,
                is_medical_diagnosis=False,
                confidence=0.0,
                wrinkle_indicator_score=0.0,
                wrinkle_count=0,
                affected_regions=[],
                region_metrics=[],
                region_scores={},
                quality=asdict(quality),
                wrinkle_mask=None,
                overlay_image=None,
                explanation=(
                    "The image was rejected because blur, brightness, or contrast "
                    "may make wrinkle indicators unreliable."
                ),
                processing_ms=processing_ms,
                debug={"request_id": request_id} if self.config.return_debug else None,
            )
        )

    # -------------------------------------------------------------------------
    # Basic Image Processing
    # -------------------------------------------------------------------------

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image

        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _apply_clahe(self, gray: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size,
        )
        return clahe.apply(gray)

    # -------------------------------------------------------------------------
    # Skin / Exclusion Masks
    # -------------------------------------------------------------------------

    def _estimate_skin_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Classical skin mask approximation.

        For better production accuracy, replace or combine this with:
        - face parsing model
        - semantic segmentation
        - your own skin segmentation service
        """

        if image.ndim == 2:
            return np.full(image.shape, 255, dtype=np.uint8)

        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        mask_ycrcb = cv2.inRange(
            ycrcb,
            np.array([0, 133, 77], dtype=np.uint8),
            np.array([255, 173, 127], dtype=np.uint8),
        )

        mask_hsv = cv2.inRange(
            hsv,
            np.array([0, 15, 35], dtype=np.uint8),
            np.array([35, 255, 255], dtype=np.uint8),
        )

        skin = cv2.bitwise_or(mask_ycrcb, mask_hsv)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)

        return skin

    def _build_exclusion_mask(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
        exclusion_masks: Optional[dict[str, np.ndarray]],
    ) -> np.ndarray:
        h, w = image.shape[:2]
        gray = self._to_gray(image)

        exclusion = np.zeros((h, w), dtype=np.uint8)

        # Exclude non-skin.
        non_skin = cv2.bitwise_not(skin_mask)
        exclusion = cv2.bitwise_or(exclusion, non_skin)

        # Approximate dark hair / eyebrow regions.
        dark_pixels = cv2.inRange(gray, 0, 48)

        top_zone = np.zeros((h, w), dtype=np.uint8)
        top_zone[: int(0.22 * h), :] = 255
        probable_hair = cv2.bitwise_and(dark_pixels, top_zone)
        exclusion = cv2.bitwise_or(exclusion, probable_hair)

        eyebrow_y1 = int(0.22 * h)
        eyebrow_y2 = int(0.38 * h)
        eyebrow_x1 = int(0.15 * w)
        eyebrow_x2 = int(0.85 * w)

        eyebrow_roi = cv2.inRange(
            gray[eyebrow_y1:eyebrow_y2, eyebrow_x1:eyebrow_x2],
            0,
            65,
        )
        exclusion[eyebrow_y1:eyebrow_y2, eyebrow_x1:eyebrow_x2] = cv2.bitwise_or(
            exclusion[eyebrow_y1:eyebrow_y2, eyebrow_x1:eyebrow_x2],
            eyebrow_roi,
        )

        # Approx lips/mouth area.
        lip_y1 = int(0.64 * h)
        lip_y2 = int(0.84 * h)
        lip_x1 = int(0.25 * w)
        lip_x2 = int(0.75 * w)
        exclusion[lip_y1:lip_y2, lip_x1:lip_x2] = 255

        # Border exclusion.
        border = max(5, int(0.018 * min(h, w)))
        exclusion[:border, :] = 255
        exclusion[-border:, :] = 255
        exclusion[:, :border] = 255
        exclusion[:, -border:] = 255

        # External masks.
        if exclusion_masks:
            for name, mask in exclusion_masks.items():
                try:
                    prepared = self._prepare_external_mask(mask, (h, w))
                    exclusion = cv2.bitwise_or(exclusion, prepared)
                except Exception as exc:
                    logger.warning("Skipping invalid exclusion mask '%s': %s", name, exc)

        return exclusion

    # -------------------------------------------------------------------------
    # Feature Extraction
    # -------------------------------------------------------------------------

    def _canny_edges(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.Canny(
            blurred,
            self.config.canny_threshold1,
            self.config.canny_threshold2,
        )

    def _gabor_response(self, gray: np.ndarray) -> np.ndarray:
        responses: list[np.ndarray] = []

        orientations = max(4, self.config.gabor_orientations)

        for theta in np.linspace(0, np.pi, orientations, endpoint=False):
            kernel = cv2.getGaborKernel(
                ksize=(self.config.gabor_kernel_size, self.config.gabor_kernel_size),
                sigma=self.config.gabor_sigma,
                theta=float(theta),
                lambd=self.config.gabor_lambda,
                gamma=self.config.gabor_gamma,
                psi=0,
                ktype=cv2.CV_32F,
            )

            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
            responses.append(np.abs(filtered))

        response = np.max(np.stack(responses, axis=0), axis=0)
        response = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX)
        response = response.astype(np.uint8)

        _, binary = cv2.threshold(
            response,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return binary

    def _hessian_response(self, gray: np.ndarray) -> np.ndarray:
        """
        Hessian-style line enhancement.

        This is not a full Frangi implementation, but it captures local
        second-derivative line structures useful for visible skin lines.
        """

        img = gray.astype(np.float32) / 255.0

        dxx = cv2.Sobel(img, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(img, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(img, cv2.CV_32F, 1, 1, ksize=3)

        trace = dxx + dyy
        discriminant = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy ** 2)

        lambda1 = 0.5 * (trace + discriminant)
        lambda2 = 0.5 * (trace - discriminant)

        response = np.maximum(np.abs(lambda1), np.abs(lambda2))
        response = cv2.normalize(response, None, 0, 255, cv2.NORM_MINMAX)
        response = response.astype(np.uint8)

        _, binary = cv2.threshold(
            response,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return binary

    def _combine_feature_masks(
        self,
        canny_mask: np.ndarray,
        gabor_mask: np.ndarray,
        hessian_mask: np.ndarray,
    ) -> np.ndarray:
        combined = cv2.bitwise_or(canny_mask, gabor_mask)
        combined = cv2.bitwise_or(combined, hessian_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=1)

        return combined

    def _filter_line_components(self, mask: np.ndarray) -> np.ndarray:
        """
        Remove small dots, pores, acne-like blobs, and thick edges.
        Keep thin line-like connected components.
        """

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8,
        )

        output = np.zeros_like(mask)

        for label in range(1, num_labels):
            x, y, w, h, area = stats[label]

            length = max(w, h)
            thickness = min(w, h)
            aspect_ratio = length / max(thickness, 1)

            if area < self.config.min_component_area:
                continue

            if length < self.config.min_component_length:
                continue

            if thickness > self.config.max_component_thickness:
                continue

            if aspect_ratio < self.config.min_component_aspect_ratio:
                continue

            output[labels == label] = 255

        return output

    # -------------------------------------------------------------------------
    # Landmarks / Regions
    # -------------------------------------------------------------------------

    def _detect_landmarks(self, image: np.ndarray) -> Optional[list[tuple[int, int]]]:
        if self._mp_face_mesh is None:
            return None

        if image.ndim != 3:
            return None

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = self._mp_face_mesh.process(rgb)

            if not result.multi_face_landmarks:
                return None

            h, w = image.shape[:2]
            points: list[tuple[int, int]] = []

            for lm in result.multi_face_landmarks[0].landmark:
                x = int(np.clip(lm.x * w, 0, w - 1))
                y = int(np.clip(lm.y * h, 0, h - 1))
                points.append((x, y))

            return points

        except Exception as exc:
            logger.warning("MediaPipe landmark detection failed: %s", exc)
            return None

    def _resolve_regions(
        self,
        image: np.ndarray,
        landmarks: Optional[list[tuple[int, int]]],
        region_map: Optional[dict[str, list[int]]],
    ) -> dict[str, list[int]]:
        if region_map:
            return self._sanitize_region_map(region_map, image.shape[:2])

        if landmarks:
            return self._regions_from_landmarks(image, landmarks)

        return self._default_regions(image)

    def _sanitize_region_map(
        self,
        region_map: dict[str, list[int]],
        shape: tuple[int, int],
    ) -> dict[str, list[int]]:
        h, w = shape
        clean: dict[str, list[int]] = {}

        allowed = {region.value for region in WrinkleRegion}

        for name, bbox in region_map.items():
            if name not in allowed:
                logger.warning("Ignoring unsupported wrinkle region '%s'", name)
                continue

            if len(bbox) != 4:
                logger.warning("Ignoring invalid bbox for region '%s'", name)
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(1, min(x2, w))
            y2 = max(1, min(y2, h))

            if x2 > x1 and y2 > y1:
                clean[name] = [x1, y1, x2, y2]

        if not clean:
            return self._default_regions(np.zeros((h, w, 3), dtype=np.uint8))

        return clean

    def _regions_from_landmarks(
        self,
        image: np.ndarray,
        landmarks: list[tuple[int, int]],
    ) -> dict[str, list[int]]:
        """
        MediaPipe landmark-based approximate facial regions.

        These regions are visual-analysis regions, not anatomical medical regions.
        """

        h, w = image.shape[:2]

        if len(landmarks) < 468:
            return self._default_regions(image)

        def safe_box(indices: list[int], pad_x: float, pad_y: float) -> list[int]:
            pts = [landmarks[i] for i in indices if 0 <= i < len(landmarks)]

            if not pts:
                return [0, 0, 1, 1]

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]

            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)

            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)

            px = int(bw * pad_x)
            py = int(bh * pad_y)

            return [
                max(0, x1 - px),
                max(0, y1 - py),
                min(w, x2 + px),
                min(h, y2 + py),
            ]

        face_xs = [p[0] for p in landmarks]
        face_ys = [p[1] for p in landmarks]

        fx1, fx2 = min(face_xs), max(face_xs)
        fy1, fy2 = min(face_ys), max(face_ys)

        face_w = max(1, fx2 - fx1)
        face_h = max(1, fy2 - fy1)

        # Common MediaPipe FaceMesh indices.
        left_eye = [33, 133, 159, 145, 153, 154, 155, 246]
        right_eye = [362, 263, 386, 374, 380, 381, 382, 466]
        mouth = [61, 291, 13, 14, 78, 308]
        left_nasolabial = [49, 129, 203, 206, 216, 61]
        right_nasolabial = [279, 358, 423, 426, 436, 291]

        left_eye_box = safe_box(left_eye, 0.90, 0.80)
        right_eye_box = safe_box(right_eye, 0.90, 0.80)
        mouth_box = safe_box(mouth, 0.90, 1.00)
        left_naso_box = safe_box(left_nasolabial, 0.25, 0.25)
        right_naso_box = safe_box(right_nasolabial, 0.25, 0.25)

        forehead = [
            max(0, fx1 + int(0.16 * face_w)),
            max(0, fy1),
            min(w, fx2 - int(0.16 * face_w)),
            min(h, fy1 + int(0.24 * face_h)),
        ]

        regions = {
            WrinkleRegion.FOREHEAD.value: forehead,
            WrinkleRegion.CROWS_FEET_LEFT.value: [
                max(0, left_eye_box[0] - int(0.18 * face_w)),
                left_eye_box[1],
                min(w, left_eye_box[0] + int(0.08 * face_w)),
                left_eye_box[3],
            ],
            WrinkleRegion.CROWS_FEET_RIGHT.value: [
                max(0, right_eye_box[2] - int(0.08 * face_w)),
                right_eye_box[1],
                min(w, right_eye_box[2] + int(0.18 * face_w)),
                right_eye_box[3],
            ],
            WrinkleRegion.UNDER_EYE_LEFT.value: [
                left_eye_box[0],
                left_eye_box[3],
                left_eye_box[2],
                min(h, left_eye_box[3] + int(0.10 * face_h)),
            ],
            WrinkleRegion.UNDER_EYE_RIGHT.value: [
                right_eye_box[0],
                right_eye_box[3],
                right_eye_box[2],
                min(h, right_eye_box[3] + int(0.10 * face_h)),
            ],
            WrinkleRegion.NASOLABIAL_LEFT.value: left_naso_box,
            WrinkleRegion.NASOLABIAL_RIGHT.value: right_naso_box,
            WrinkleRegion.SMILE_LINES.value: [
                max(0, mouth_box[0] - int(0.08 * face_w)),
                mouth_box[1],
                min(w, mouth_box[2] + int(0.08 * face_w)),
                min(h, mouth_box[3] + int(0.08 * face_h)),
            ],
            WrinkleRegion.NECK_LINES.value: [
                max(0, fx1 + int(0.12 * face_w)),
                min(h, fy2),
                min(w, fx2 - int(0.12 * face_w)),
                h,
            ],
        }

        return self._sanitize_region_map(regions, image.shape[:2])

    def _default_regions(self, image: np.ndarray) -> dict[str, list[int]]:
        h, w = image.shape[:2]

        return {
            WrinkleRegion.FOREHEAD.value: [
                int(0.20 * w), int(0.05 * h), int(0.80 * w), int(0.24 * h)
            ],
            WrinkleRegion.CROWS_FEET_LEFT.value: [
                int(0.05 * w), int(0.28 * h), int(0.28 * w), int(0.46 * h)
            ],
            WrinkleRegion.CROWS_FEET_RIGHT.value: [
                int(0.72 * w), int(0.28 * h), int(0.95 * w), int(0.46 * h)
            ],
            WrinkleRegion.UNDER_EYE_LEFT.value: [
                int(0.22 * w), int(0.38 * h), int(0.45 * w), int(0.52 * h)
            ],
            WrinkleRegion.UNDER_EYE_RIGHT.value: [
                int(0.55 * w), int(0.38 * h), int(0.78 * w), int(0.52 * h)
            ],
            WrinkleRegion.NASOLABIAL_LEFT.value: [
                int(0.25 * w), int(0.48 * h), int(0.46 * w), int(0.72 * h)
            ],
            WrinkleRegion.NASOLABIAL_RIGHT.value: [
                int(0.54 * w), int(0.48 * h), int(0.75 * w), int(0.72 * h)
            ],
            WrinkleRegion.SMILE_LINES.value: [
                int(0.22 * w), int(0.54 * h), int(0.78 * w), int(0.76 * h)
            ],
            WrinkleRegion.NECK_LINES.value: [
                int(0.18 * w), int(0.82 * h), int(0.82 * w), int(0.98 * h)
            ],
        }

    # -------------------------------------------------------------------------
    # Scoring
    # -------------------------------------------------------------------------

    def _score_regions(
        self,
        wrinkle_mask: np.ndarray,
        regions: dict[str, list[int]],
        quality_score: float,
        offset: tuple[int, int],
    ) -> tuple[list[RegionMetric], dict[str, float]]:
        h, w = wrinkle_mask.shape[:2]
        ox, oy = offset

        metrics: list[RegionMetric] = []
        scores: dict[str, float] = {}

        for region_name, bbox in regions.items():
            x1, y1, x2, y2 = [int(v) for v in bbox]

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(1, min(x2, w))
            y2 = max(1, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                continue

            roi = wrinkle_mask[y1:y2, x1:x2]
            region_area = max(1, int(roi.shape[0] * roi.shape[1]))
            wrinkle_pixels = int(np.count_nonzero(roi))
            density = wrinkle_pixels / region_area
            component_count = self._count_line_components(roi)

            density_score = min(1.0, density * 22.0)
            count_score = min(
                1.0,
                component_count / float(self.config.max_expected_components_per_region),
            )

            raw_score = 0.62 * density_score + 0.38 * count_score

            # Poor quality should reduce confidence, not fake certainty.
            quality_adjusted = raw_score * max(0.35, quality_score)
            confidence = float(np.clip(quality_adjusted, 0.0, 1.0))

            severity = self._severity_from_confidence(confidence)

            scores[region_name] = confidence

            explanation = self._region_explanation(
                region_name=region_name,
                confidence=confidence,
                wrinkle_count=component_count,
                density=density,
            )

            if confidence >= self.config.region_confidence_threshold:
                metrics.append(
                    RegionMetric(
                        region=region_name,
                        bbox=[x1 + ox, y1 + oy, x2 + ox, y2 + oy],
                        confidence=round(confidence, 4),
                        severity_label=severity,
                        wrinkle_count=int(component_count),
                        wrinkle_pixel_area=int(wrinkle_pixels),
                        density=round(float(density), 6),
                        explanation=explanation,
                    )
                )

        return metrics, scores

    def _count_line_components(self, roi: np.ndarray) -> int:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            roi,
            connectivity=8,
        )

        count = 0

        for label in range(1, num_labels):
            x, y, w, h, area = stats[label]

            length = max(w, h)
            thickness = min(w, h)
            aspect_ratio = length / max(thickness, 1)

            if area < self.config.min_component_area:
                continue

            if length < self.config.min_component_length:
                continue

            if thickness > self.config.max_component_thickness:
                continue

            if aspect_ratio < self.config.min_component_aspect_ratio:
                continue

            count += 1

        return count

    def _compute_global_confidence(
        self,
        region_scores: dict[str, float],
        wrinkle_count: int,
        quality_score: float,
    ) -> float:
        if not region_scores:
            return 0.0

        values = list(region_scores.values())

        mean_score = float(np.mean(values))
        max_score = float(np.max(values))
        active_regions = sum(
            1 for value in values
            if value >= self.config.region_confidence_threshold
        )
        active_region_factor = min(1.0, active_regions / 5.0)
        count_factor = min(1.0, wrinkle_count / 45.0)

        confidence = (
            0.42 * mean_score
            + 0.28 * max_score
            + 0.15 * active_region_factor
            + 0.15 * count_factor
        )

        confidence *= max(0.35, quality_score)

        return float(np.clip(confidence, 0.0, 1.0))

    def _compute_wrinkle_indicator_score(
        self,
        region_scores: dict[str, float],
        wrinkle_count: int,
        quality_score: float,
    ) -> float:
        """
        Returns score from 0 to 100.

        Higher score = more visible AI-estimated wrinkle indicators.
        """

        if not region_scores:
            return 0.0

        values = list(region_scores.values())

        weighted_region_score = float(np.mean(values))
        max_region_score = float(np.max(values))
        count_score = min(1.0, wrinkle_count / 60.0)

        score = (
            0.50 * weighted_region_score
            + 0.30 * max_region_score
            + 0.20 * count_score
        ) * 100.0

        # Low image quality reduces certainty and score strength.
        score *= max(0.45, quality_score)

        return float(np.clip(score, 0.0, 100.0))

    def _severity_from_confidence(self, confidence: float) -> str:
        if confidence < self.config.region_confidence_threshold:
            return WrinkleSeverityLabel.NONE_VISIBLE.value

        if confidence < 0.35:
            return WrinkleSeverityLabel.LOW.value

        if confidence < 0.65:
            return WrinkleSeverityLabel.MODERATE.value

        return WrinkleSeverityLabel.HIGH.value

    def _region_explanation(
        self,
        region_name: str,
        confidence: float,
        wrinkle_count: int,
        density: float,
    ) -> str:
        severity = self._severity_from_confidence(confidence)

        if severity == WrinkleSeverityLabel.NONE_VISIBLE.value:
            return (
                f"No strong AI-estimated wrinkle indicators were detected in "
                f"the {region_name.replace('_', ' ')} region."
            )

        return (
            f"The {region_name.replace('_', ' ')} region shows {severity.replace('_', ' ')} "
            f"AI-estimated wrinkle indicators based on line density, line-like "
            f"texture structures, and component count. Detected line components: "
            f"{wrinkle_count}, density: {density:.6f}."
        )

    def _build_explanation(
        self,
        wrinkle_indicator_score: float,
        affected_regions: list[str],
        quality: ImageQualityReport,
        wrinkle_count: int,
    ) -> str:
        if not affected_regions:
            return (
                "No strong AI-estimated wrinkle indicators were detected. "
                "This result is a visual proxy only and not a medical diagnosis."
            )

        region_text = ", ".join(region.replace("_", " ") for region in affected_regions)

        explanation = (
            f"AI-estimated wrinkle indicators were detected mainly in: {region_text}. "
            f"The overall wrinkle indicator score is {wrinkle_indicator_score:.2f}/100, "
            f"based on visible line-like texture density, wrinkle-prone facial regions, "
            f"and detected line components. Total detected line components: {wrinkle_count}. "
            f"This is a visual proxy only and not a medical diagnosis."
        )

        if quality.warnings:
            explanation += " Image quality notes: " + " ".join(quality.warnings)

        return explanation

    # -------------------------------------------------------------------------
    # Deep Model Hook
    # -------------------------------------------------------------------------

    def _safe_deep_model_mask(self, image: np.ndarray) -> np.ndarray:
        if self.deep_model is None:
            return np.zeros(image.shape[:2], dtype=np.uint8)

        try:
            mask = self.deep_model.predict_mask(image)

            if not isinstance(mask, np.ndarray):
                raise TypeError("Deep model returned non-NumPy mask")

            if mask.ndim == 3:
                mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(
                    mask,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            if mask.dtype != np.uint8:
                mask = np.clip(mask, 0, 255).astype(np.uint8)

            _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            return binary

        except Exception as exc:
            logger.warning("Deep wrinkle model prediction failed: %s", exc)
            return np.zeros(image.shape[:2], dtype=np.uint8)

    def _fuse_classical_and_deep_masks(
        self,
        classical_mask: np.ndarray,
        deep_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Conservative fusion:
        - Deep model can add wrinkle regions.
        - Classical mask preserves line-like structure.
        """

        fused = cv2.bitwise_or(classical_mask, deep_mask)
        fused = self._filter_line_components(fused)
        return fused

    # -------------------------------------------------------------------------
    # Encoding / Visualization
    # -------------------------------------------------------------------------

    def _encode_png_base64(self, image: np.ndarray) -> str:
        success, encoded = cv2.imencode(".png", image)

        if not success:
            raise RuntimeError("Failed to encode image as PNG")

        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    def _create_overlay_base64(
        self,
        image: np.ndarray,
        wrinkle_mask: np.ndarray,
        region_metrics: list[RegionMetric],
    ) -> str:
        if image.ndim == 2:
            overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            overlay = image.copy()

        mask_colored = np.zeros_like(overlay)
        mask_colored[:, :, 2] = wrinkle_mask

        blended = cv2.addWeighted(overlay, 0.78, mask_colored, 0.55, 0)

        for metric in region_metrics:
            x1, y1, x2, y2 = metric.bbox
            cv2.rectangle(blended, (x1, y1), (x2, y2), (0, 180, 255), 1)
            cv2.putText(
                blended,
                metric.region,
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )

        return self._encode_png_base64(blended)


# =============================================================================
# Example Local Test
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    sample_path = "sample_face.jpg"
    img = cv2.imread(sample_path)

    if img is None:
        raise FileNotFoundError(
            f"Could not read {sample_path}. Add a test face image or update path."
        )

    detector = WrinkleDetector(
        WrinkleDetectorConfig(
            use_mediapipe_landmarks=True,
            return_mask_base64=False,
            return_overlay_base64=False,
            return_debug=True,
            reject_poor_quality=False,
        )
    )

    output = detector.detect(img, request_id="local-test")
    print(output)
