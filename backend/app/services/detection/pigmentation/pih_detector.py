"""
pih_detector.py
================

Production-ready PIH-like visual indicator detector for an AI dermatology platform.

Responsibility:
Detect post-inflammatory hyperpigmentation-like visual marks, especially post-acne
dark marks, from facial skin images.

Important:
- This module does NOT diagnose PIH.
- It only estimates "PIH-like visual indicators" from image patterns.
- For medical-grade deployment, validate with dermatologist-labeled datasets.

Supported inputs:
- OpenCV BGR image / NumPy array
- Optional acne detections
- Optional skin mask
- Optional facial region masks
- Optional Fitzpatrick skin type
- Optional pigmentation mask
- Optional previous analysis for longitudinal tracking

Main class:
- PIHDetector

Public methods:
- analyze()
- detect_candidate_marks()
- associate_with_acne()
- calculate_pih_score()
- generate_overlay()
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# =============================================================================
# Type aliases
# =============================================================================

ImageArray = np.ndarray
MaskArray = np.ndarray
BBox = Tuple[int, int, int, int]
Point = Tuple[int, int]


# =============================================================================
# Enums
# =============================================================================

class FitzpatrickSkinType(str, Enum):
    UNKNOWN = "unknown"
    TYPE_I = "I"
    TYPE_II = "II"
    TYPE_III = "III"
    TYPE_IV = "IV"
    TYPE_V = "V"
    TYPE_VI = "VI"


class PIHColorFamily(str, Enum):
    BROWN_RESIDUAL = "brown_residual_mark"
    PURPLE_GRAY_RESIDUAL = "purple_gray_residual_mark"
    GRAY_BROWN_DARK = "gray_brown_dark_mark"
    BROWN_TONE_DEVIATION = "brown_tone_deviation"
    DARK_COLOR_DEVIATION = "dark_color_deviation"


class PIHLikelihoodLevel(str, Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass(frozen=True)
class PIHDetectorConfig:
    """
    Runtime configuration for PIHDetector.
    """

    # Candidate morphology
    min_component_area_px: int = 8
    max_component_area_ratio: float = 0.015
    min_circularity: float = 0.10
    max_aspect_ratio: float = 4.8
    max_candidates: int = 500

    # Local baseline
    local_baseline_radius_px: int = 19
    adaptive_block_size: int = 41
    adaptive_c: float = 2.0

    # Base color deviation thresholds
    dark_delta_l_min: float = 5.0
    chroma_delta_min: float = 2.0
    hsv_v_delta_min: float = 7.0

    # Hue ranges in OpenCV HSV hue scale: 0-179
    brown_hue_min: int = 5
    brown_hue_max: int = 38
    purple_gray_hue_min: int = 105
    purple_gray_hue_max: int = 165

    # Acne association
    acne_association_distance_px: int = 45
    acne_bbox_expansion_ratio: float = 1.4

    # False-positive suppression
    suppress_active_redness: bool = True
    suppress_broad_shadows: bool = True
    suppress_beard_follicles: bool = True
    suppress_large_moles: bool = True
    shadow_component_area_ratio: float = 0.035

    # Overlay
    overlay_alpha: float = 0.42
    overlay_draw_boxes: bool = True
    heatmap_blur_sigma: float = 5.0

    # Output
    include_candidate_details: bool = True
    include_arrays_default: bool = False

    # Longitudinal tracking
    enable_longitudinal_tracking_hook: bool = True

    # Future model hook
    enable_deep_model_hook: bool = False

    # Debug
    debug: bool = False


@dataclass
class PIHCandidate:
    candidate_id: int
    bbox: BBox
    center: Point
    area_px: int
    radius_px: float
    contour_area_px: float
    circularity: float
    aspect_ratio: float

    mean_lab: Tuple[float, float, float]
    baseline_lab: Tuple[float, float, float]
    delta_l: float
    delta_a: float
    delta_b: float
    delta_e: float

    hsv_hue: float
    hsv_saturation: float
    hsv_value: float

    color_family: str
    region: Optional[str]

    acne_association_score: float
    severity_0_100: float
    confidence_0_1: float

    false_positive_risk: Dict[str, float] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "bbox": [int(v) for v in self.bbox],
            "center": [int(self.center[0]), int(self.center[1])],
            "area_px": int(self.area_px),
            "radius_px": round(float(self.radius_px), 3),
            "contour_area_px": round(float(self.contour_area_px), 3),
            "circularity": round(float(self.circularity), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "mean_lab": [round(float(v), 3) for v in self.mean_lab],
            "baseline_lab": [round(float(v), 3) for v in self.baseline_lab],
            "delta_l": round(float(self.delta_l), 3),
            "delta_a": round(float(self.delta_a), 3),
            "delta_b": round(float(self.delta_b), 3),
            "delta_e": round(float(self.delta_e), 3),
            "hsv_hue": round(float(self.hsv_hue), 3),
            "hsv_saturation": round(float(self.hsv_saturation), 3),
            "hsv_value": round(float(self.hsv_value), 3),
            "color_family": self.color_family,
            "region": self.region,
            "acne_association_score": round(float(self.acne_association_score), 4),
            "severity_0_100": round(float(self.severity_0_100), 2),
            "confidence_0_1": round(float(self.confidence_0_1), 4),
            "false_positive_risk": {
                str(k): round(float(v), 4)
                for k, v in self.false_positive_risk.items()
            },
        }


@dataclass
class PIHAnalysisResult:
    pih_likelihood_0_100: float
    pih_likelihood_level: str
    pih_count_estimate: int
    affected_area_percent: float
    confidence: float
    acne_to_pih_association_score: float
    region_density: Dict[str, Dict[str, float]]
    candidate_points: List[Dict[str, Any]]
    lesion_level_severity: List[Dict[str, Any]]
    explanation: str
    metadata: Dict[str, Any]
    pih_mask: Optional[MaskArray] = None
    overlay: Optional[ImageArray] = None

    def to_json(self, include_arrays: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "pih_likelihood_0_100": round(float(self.pih_likelihood_0_100), 2),
            "pih_likelihood_level": self.pih_likelihood_level,
            "pih_count_estimate": int(self.pih_count_estimate),
            "affected_area_percent": round(float(self.affected_area_percent), 4),
            "confidence": round(float(self.confidence), 4),
            "acne_to_pih_association_score": round(
                float(self.acne_to_pih_association_score), 4
            ),
            "region_density": self.region_density,
            "candidate_points": self.candidate_points,
            "lesion_level_severity": self.lesion_level_severity,
            "explanation": self.explanation,
            "metadata": self.metadata,
            "pih_mask_available": self.pih_mask is not None,
            "overlay_available": self.overlay is not None,
        }

        if include_arrays:
            payload["pih_mask"] = (
                self.pih_mask.astype(np.uint8).tolist()
                if self.pih_mask is not None
                else None
            )
            payload["overlay"] = (
                self.overlay.astype(np.uint8).tolist()
                if self.overlay is not None
                else None
            )

        return payload


# =============================================================================
# Main detector
# =============================================================================

class PIHDetector:
    """
    Production-ready detector for PIH-like visual indicators.

    This is a classical computer-vision detector, not a medical diagnosis model.
    """

    def __init__(self, config: Optional[PIHDetectorConfig] = None) -> None:
        self.config = config or PIHDetectorConfig()
        self.logger = logger.getChild(self.__class__.__name__)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def analyze(
        self,
        image: ImageArray,
        acne_detections: Optional[Sequence[Mapping[str, Any]]] = None,
        skin_mask: Optional[MaskArray] = None,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
        fitzpatrick_skin_type: Optional[Union[str, FitzpatrickSkinType]] = None,
        pigmentation_mask: Optional[MaskArray] = None,
        previous_analysis: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
        return_arrays: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Run full PIH-like visual indicator analysis.

        Returns a JSON-safe dictionary.
        """

        started_at = time.perf_counter()
        request_id = request_id or str(uuid.uuid4())
        include_arrays = (
            self.config.include_arrays_default
            if return_arrays is None
            else bool(return_arrays)
        )

        try:
            self.logger.info(
                "Starting PIH-like visual indicator analysis",
                extra={"request_id": request_id},
            )

            image_bgr = self._validate_image(image)
            height, width = image_bgr.shape[:2]

            skin_mask_u8 = self._prepare_mask(
                skin_mask,
                shape_hw=(height, width),
                default_full=True,
                name="skin_mask",
            )

            pigmentation_mask_u8 = self._prepare_mask(
                pigmentation_mask,
                shape_hw=(height, width),
                default_full=False,
                name="pigmentation_mask",
            )

            region_masks_u8 = self._prepare_region_masks(
                facial_region_masks,
                shape_hw=(height, width),
            )

            skin_type = self._normalize_fitzpatrick(fitzpatrick_skin_type)

            normalized = self._normalize_lighting(image_bgr, skin_mask_u8)

            lab = cv2.cvtColor(normalized, cv2.COLOR_BGR2LAB)
            hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)

            candidates, pih_mask = self.detect_candidate_marks(
                image=normalized,
                lab=lab,
                hsv=hsv,
                skin_mask=skin_mask_u8,
                facial_region_masks=region_masks_u8,
                pigmentation_mask=pigmentation_mask_u8,
                acne_detections=acne_detections,
                fitzpatrick_skin_type=skin_type,
            )

            candidates = self.associate_with_acne(
                candidates=candidates,
                acne_detections=acne_detections,
                image_shape=(height, width),
            )

            score_payload = self.calculate_pih_score(
                candidates=candidates,
                pih_mask=pih_mask,
                skin_mask=skin_mask_u8,
                facial_region_masks=region_masks_u8,
                image_shape=(height, width),
                previous_analysis=previous_analysis,
            )

            overlay = self.generate_overlay(
                image=image_bgr,
                pih_mask=pih_mask,
                candidates=candidates,
            )

            processing_time_ms = round((time.perf_counter() - started_at) * 1000.0, 3)

            likelihood = float(score_payload["pih_likelihood_0_100"])
            likelihood_level = self._likelihood_level(likelihood)

            candidate_points = [
                {
                    "candidate_id": int(candidate.candidate_id),
                    "point": [
                        int(candidate.center[0]),
                        int(candidate.center[1]),
                    ],
                    "region": candidate.region,
                    "severity_0_100": round(float(candidate.severity_0_100), 2),
                    "confidence_0_1": round(float(candidate.confidence_0_1), 4),
                    "color_family": candidate.color_family,
                }
                for candidate in candidates
            ]

            lesion_details = (
                [candidate.to_json() for candidate in candidates]
                if self.config.include_candidate_details
                else []
            )

            explanation = self._build_explanation(
                likelihood=likelihood,
                likelihood_level=likelihood_level,
                candidate_count=len(candidates),
                affected_area_percent=float(score_payload["affected_area_percent"]),
                acne_association_score=float(
                    score_payload["acne_to_pih_association_score"]
                ),
                skin_type=skin_type,
                used_acne=bool(acne_detections),
            )

            result = PIHAnalysisResult(
                pih_likelihood_0_100=likelihood,
                pih_likelihood_level=likelihood_level.value,
                pih_count_estimate=len(candidates),
                affected_area_percent=float(score_payload["affected_area_percent"]),
                confidence=float(score_payload["confidence"]),
                acne_to_pih_association_score=float(
                    score_payload["acne_to_pih_association_score"]
                ),
                region_density=score_payload["region_density"],
                candidate_points=candidate_points,
                lesion_level_severity=lesion_details,
                explanation=explanation,
                metadata={
                    "request_id": request_id,
                    "analysis_type": "PIH-like visual indicators",
                    "diagnosis": False,
                    "clinical_claim": False,
                    "image_width": int(width),
                    "image_height": int(height),
                    "fitzpatrick_skin_type": skin_type.value,
                    "used_acne_detections": bool(acne_detections),
                    "used_skin_mask": skin_mask is not None,
                    "used_facial_region_masks": facial_region_masks is not None,
                    "used_pigmentation_mask": pigmentation_mask is not None,
                    "used_previous_analysis": previous_analysis is not None,
                    "longitudinal_tracking": score_payload.get(
                        "longitudinal_tracking"
                    ),
                    "processing_time_ms": processing_time_ms,
                    "engine": "classical_cv",
                    "deep_model_used": False,
                    "version": "2.0.0",
                },
                pih_mask=pih_mask,
                overlay=overlay,
            )

            self.logger.info(
                "Completed PIH-like visual indicator analysis",
                extra={
                    "request_id": request_id,
                    "pih_likelihood_0_100": likelihood,
                    "candidate_count": len(candidates),
                    "processing_time_ms": processing_time_ms,
                },
            )

            return result.to_json(include_arrays=include_arrays)

        except Exception as exc:
            self.logger.exception(
                "PIH-like visual indicator analysis failed",
                extra={"request_id": request_id, "error": str(exc)},
            )
            return self._error_response(
                error=str(exc),
                request_id=request_id,
                processing_time_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            )

    def detect_candidate_marks(
        self,
        image: ImageArray,
        lab: Optional[ImageArray] = None,
        hsv: Optional[ImageArray] = None,
        skin_mask: Optional[MaskArray] = None,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
        pigmentation_mask: Optional[MaskArray] = None,
        acne_detections: Optional[Sequence[Mapping[str, Any]]] = None,
        fitzpatrick_skin_type: Optional[Union[str, FitzpatrickSkinType]] = None,
    ) -> Tuple[List[PIHCandidate], MaskArray]:
        """
        Detect PIH-like candidate marks using:
        - LAB local baseline deviation
        - HSV brown / purple-gray residual mark patterns
        - morphology
        - false-positive filtering
        """

        image_bgr = self._validate_image(image)
        height, width = image_bgr.shape[:2]

        lab_img = lab if lab is not None else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        hsv_img = hsv if hsv is not None else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        skin_mask_u8 = self._prepare_mask(
            skin_mask,
            shape_hw=(height, width),
            default_full=True,
            name="skin_mask",
        )

        pigmentation_mask_u8 = self._prepare_mask(
            pigmentation_mask,
            shape_hw=(height, width),
            default_full=False,
            name="pigmentation_mask",
        )

        region_masks_u8 = self._prepare_region_masks(
            facial_region_masks,
            shape_hw=(height, width),
        )

        skin_type = self._normalize_fitzpatrick(fitzpatrick_skin_type)
        thresholds = self._thresholds_for_skin_type(skin_type)

        lab_f = lab_img.astype(np.float32)
        hsv_f = hsv_img.astype(np.float32)

        l_channel = lab_f[:, :, 0]
        a_channel = lab_f[:, :, 1]
        b_channel = lab_f[:, :, 2]

        h_channel = hsv_f[:, :, 0]
        s_channel = hsv_f[:, :, 1]
        v_channel = hsv_f[:, :, 2]

        baseline_l = self._local_baseline(l_channel, skin_mask_u8)
        baseline_a = self._local_baseline(a_channel, skin_mask_u8)
        baseline_b = self._local_baseline(b_channel, skin_mask_u8)
        baseline_v = self._local_baseline(v_channel, skin_mask_u8)

        delta_l = baseline_l - l_channel
        delta_a = a_channel - baseline_a
        delta_b = b_channel - baseline_b
        delta_v = baseline_v - v_channel

        chroma_delta = np.sqrt(np.square(delta_a) + np.square(delta_b))

        skin_area_mask = skin_mask_u8 > 0

        dark_like = (
            (delta_l >= thresholds["dark_delta_l_min"])
            & (delta_v >= thresholds["hsv_v_delta_min"])
            & skin_area_mask
        )

        brown_like = (
            (h_channel >= self.config.brown_hue_min)
            & (h_channel <= self.config.brown_hue_max)
            & (s_channel >= thresholds["brown_min_saturation"])
            & (delta_l >= thresholds["brown_delta_l_min"])
            & skin_area_mask
        )

        purple_gray_like = (
            (h_channel >= self.config.purple_gray_hue_min)
            & (h_channel <= self.config.purple_gray_hue_max)
            & (s_channel >= thresholds["purple_min_saturation"])
            & (s_channel <= thresholds["purple_max_saturation"])
            & (delta_l >= thresholds["purple_delta_l_min"])
            & skin_area_mask
        )

        chroma_like = (
            (chroma_delta >= thresholds["chroma_delta_min"])
            & (delta_l >= thresholds["chroma_dark_delta_l_min"])
            & skin_area_mask
        )

        candidate_bool = dark_like & (brown_like | purple_gray_like | chroma_like)

        if pigmentation_mask_u8 is not None and np.any(pigmentation_mask_u8 > 0):
            expanded_pigmentation = cv2.dilate(
                pigmentation_mask_u8,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                iterations=1,
            )
            strong_dark = delta_l >= thresholds["strong_dark_delta_l"]
            candidate_bool = candidate_bool & (
                (expanded_pigmentation > 0) | strong_dark
            )

        candidate_mask = (candidate_bool.astype(np.uint8) * 255)

        candidate_mask = self._suppress_false_positives(
            image=image_bgr,
            lab=lab_img,
            hsv=hsv_img,
            candidate_mask=candidate_mask,
            skin_mask=skin_mask_u8,
        )

        candidate_mask = self._clean_mask(candidate_mask)

        candidates = self._extract_candidates(
            candidate_mask=candidate_mask,
            lab=lab_img,
            hsv=hsv_img,
            baseline_l=baseline_l,
            baseline_a=baseline_a,
            baseline_b=baseline_b,
            delta_l=delta_l,
            delta_a=delta_a,
            delta_b=delta_b,
            facial_region_masks=region_masks_u8,
            image_shape=(height, width),
            fitzpatrick_skin_type=skin_type,
        )

        candidates = candidates[: self.config.max_candidates]

        final_mask = np.zeros((height, width), dtype=np.uint8)

        for candidate in candidates:
            x1, y1, x2, y2 = candidate.bbox
            final_mask[y1:y2, x1:x2] = np.maximum(
                final_mask[y1:y2, x1:x2],
                candidate_mask[y1:y2, x1:x2],
            )

        final_mask = cv2.bitwise_and(final_mask, skin_mask_u8)

        return candidates, final_mask

    def associate_with_acne(
        self,
        candidates: Sequence[PIHCandidate],
        acne_detections: Optional[Sequence[Mapping[str, Any]]] = None,
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> List[PIHCandidate]:
        """
        Associate PIH-like marks with current/previous acne detections.
        """

        if not candidates:
            return []

        if not acne_detections:
            return list(candidates)

        height: Optional[int] = None
        width: Optional[int] = None

        if image_shape is not None:
            height, width = image_shape

        acne_boxes: List[BBox] = []
        acne_centers: List[Point] = []

        for detection in acne_detections:
            bbox = self._parse_bbox(detection, width=width, height=height)
            if bbox is None:
                continue

            expanded = self._expand_bbox(
                bbox=bbox,
                ratio=self.config.acne_bbox_expansion_ratio,
                width=width,
                height=height,
            )

            acne_boxes.append(expanded)

            x1, y1, x2, y2 = bbox
            acne_centers.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        if not acne_boxes:
            return list(candidates)

        updated: List[PIHCandidate] = []

        for candidate in candidates:
            score = 0.0

            for box in acne_boxes:
                if self._point_in_bbox(candidate.center, box):
                    score = max(score, 1.0)

            for acne_center in acne_centers:
                distance = self._distance(candidate.center, acne_center)
                if distance <= self.config.acne_association_distance_px:
                    proximity_score = 1.0 - (
                        distance / max(1.0, self.config.acne_association_distance_px)
                    )
                    score = max(score, proximity_score)

            candidate.acne_association_score = float(np.clip(score, 0.0, 1.0))
            candidate.confidence_0_1 = float(
                np.clip(candidate.confidence_0_1 + 0.12 * score, 0.0, 1.0)
            )
            candidate.severity_0_100 = float(
                np.clip(candidate.severity_0_100 + 5.0 * score, 0.0, 100.0)
            )

            updated.append(candidate)

        return updated

    def calculate_pih_score(
        self,
        candidates: Sequence[PIHCandidate],
        pih_mask: MaskArray,
        skin_mask: Optional[MaskArray],
        facial_region_masks: Optional[Mapping[str, MaskArray]],
        image_shape: Tuple[int, int],
        previous_analysis: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Calculate global PIH-like likelihood score and region-wise density.
        """

        height, width = image_shape

        skin_mask_u8 = self._prepare_mask(
            skin_mask,
            shape_hw=(height, width),
            default_full=True,
            name="skin_mask",
        )

        region_masks_u8 = self._prepare_region_masks(
            facial_region_masks,
            shape_hw=(height, width),
        )

        skin_area_px = max(1, int(np.count_nonzero(skin_mask_u8)))
        affected_area_px = int(np.count_nonzero(cv2.bitwise_and(pih_mask, skin_mask_u8)))
        affected_area_percent = 100.0 * affected_area_px / skin_area_px

        candidate_count = len(candidates)

        mean_severity = (
            float(np.mean([candidate.severity_0_100 for candidate in candidates]))
            if candidates
            else 0.0
        )

        mean_confidence = (
            float(np.mean([candidate.confidence_0_1 for candidate in candidates]))
            if candidates
            else 0.0
        )

        mean_acne_association = (
            float(np.mean([candidate.acne_association_score for candidate in candidates]))
            if candidates
            else 0.0
        )

        count_score = self._soft_score(candidate_count, soft_max=45.0, scale=100.0)
        area_score = self._soft_score(affected_area_percent, soft_max=4.5, scale=100.0)

        likelihood = (
            0.33 * count_score
            + 0.25 * area_score
            + 0.27 * mean_severity
            + 0.15 * (mean_acne_association * 100.0)
        )

        likelihood = float(np.clip(likelihood, 0.0, 100.0))

        region_density = self._calculate_region_density(
            candidates=candidates,
            pih_mask=pih_mask,
            skin_mask=skin_mask_u8,
            facial_region_masks=region_masks_u8,
            image_shape=(height, width),
        )

        confidence = self._global_confidence(
            candidate_count=candidate_count,
            mean_candidate_confidence=mean_confidence,
            affected_area_percent=affected_area_percent,
            skin_area_px=skin_area_px,
            region_density=region_density,
        )

        longitudinal = self._longitudinal_compare(
            previous_analysis=previous_analysis,
            current_likelihood=likelihood,
            current_count=candidate_count,
            current_affected_area_percent=affected_area_percent,
        )

        if longitudinal is not None:
            confidence = float(np.clip(confidence + 0.03, 0.0, 1.0))

        return {
            "pih_likelihood_0_100": likelihood,
            "affected_area_percent": affected_area_percent,
            "confidence": confidence,
            "acne_to_pih_association_score": mean_acne_association,
            "region_density": region_density,
            "longitudinal_tracking": longitudinal,
        }

    def generate_overlay(
        self,
        image: ImageArray,
        pih_mask: Optional[MaskArray],
        candidates: Optional[Sequence[PIHCandidate]] = None,
    ) -> ImageArray:
        """
        Generate OpenCV BGR overlay image for visualization.
        """

        image_bgr = self._validate_image(image)
        overlay = image_bgr.copy()

        if pih_mask is None:
            return overlay

        height, width = image_bgr.shape[:2]

        mask = self._prepare_mask(
            pih_mask,
            shape_hw=(height, width),
            default_full=False,
            name="pih_mask",
        )

        if mask is None or not np.any(mask > 0):
            return overlay

        heat = np.zeros_like(image_bgr, dtype=np.uint8)
        heat[:, :, 2] = mask

        if self.config.heatmap_blur_sigma > 0:
            kernel_size = int(max(3, round(self.config.heatmap_blur_sigma * 4))) | 1
            heat = cv2.GaussianBlur(
                heat,
                (kernel_size, kernel_size),
                self.config.heatmap_blur_sigma,
            )

        alpha = float(np.clip(self.config.overlay_alpha, 0.0, 1.0))
        overlay = cv2.addWeighted(overlay, 1.0, heat, alpha, 0)

        if candidates:
            for candidate in candidates:
                radius = max(3, int(round(candidate.radius_px)))
                cv2.circle(overlay, candidate.center, radius, (0, 180, 255), 1)

                if self.config.overlay_draw_boxes:
                    x1, y1, x2, y2 = candidate.bbox
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 180, 255), 1)

        return overlay

    # -------------------------------------------------------------------------
    # Internal preprocessing
    # -------------------------------------------------------------------------

    def _validate_image(self, image: ImageArray) -> ImageArray:
        if image is None:
            raise ValueError("Input image is None.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim != 3:
            raise ValueError("Input image must have shape HxWx3 or HxWx4.")

        if image.shape[2] not in (3, 4):
            raise ValueError("Input image must be BGR/BGRA with 3 or 4 channels.")

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        height, width = image.shape[:2]

        if height < 64 or width < 64:
            raise ValueError("Input image is too small for reliable PIH-like analysis.")

        return image

    def _prepare_mask(
        self,
        mask: Optional[MaskArray],
        shape_hw: Tuple[int, int],
        default_full: bool,
        name: str,
    ) -> Optional[MaskArray]:
        height, width = shape_hw

        if mask is None:
            if default_full:
                return np.full((height, width), 255, dtype=np.uint8)
            return None

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array.")

        if mask.size == 0:
            raise ValueError(f"{name} is empty.")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        if mask.ndim != 2:
            raise ValueError(f"{name} must be a 2D binary mask or 3-channel image.")

        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        mask_u8 = mask.astype(np.uint8)
        _, binary = cv2.threshold(mask_u8, 0, 255, cv2.THRESH_BINARY)

        return binary

    def _prepare_region_masks(
        self,
        facial_region_masks: Optional[Mapping[str, MaskArray]],
        shape_hw: Tuple[int, int],
    ) -> Dict[str, MaskArray]:
        if not facial_region_masks:
            return {}

        prepared: Dict[str, MaskArray] = {}

        for region_name, region_mask in facial_region_masks.items():
            try:
                mask = self._prepare_mask(
                    region_mask,
                    shape_hw=shape_hw,
                    default_full=False,
                    name=f"facial_region_mask:{region_name}",
                )

                if mask is not None and np.any(mask > 0):
                    prepared[str(region_name)] = mask

            except Exception as exc:
                self.logger.warning(
                    "Skipping invalid facial region mask",
                    extra={
                        "region": region_name,
                        "error": str(exc),
                    },
                )

        return prepared

    def _normalize_fitzpatrick(
        self,
        value: Optional[Union[str, FitzpatrickSkinType]],
    ) -> FitzpatrickSkinType:
        if value is None:
            return FitzpatrickSkinType.UNKNOWN

        if isinstance(value, FitzpatrickSkinType):
            return value

        text = str(value).strip().upper()
        text = text.replace("TYPE", "").replace("_", "").replace("-", "").strip()

        mapping = {
            "1": FitzpatrickSkinType.TYPE_I,
            "I": FitzpatrickSkinType.TYPE_I,
            "2": FitzpatrickSkinType.TYPE_II,
            "II": FitzpatrickSkinType.TYPE_II,
            "3": FitzpatrickSkinType.TYPE_III,
            "III": FitzpatrickSkinType.TYPE_III,
            "4": FitzpatrickSkinType.TYPE_IV,
            "IV": FitzpatrickSkinType.TYPE_IV,
            "5": FitzpatrickSkinType.TYPE_V,
            "V": FitzpatrickSkinType.TYPE_V,
            "6": FitzpatrickSkinType.TYPE_VI,
            "VI": FitzpatrickSkinType.TYPE_VI,
        }

        return mapping.get(text, FitzpatrickSkinType.UNKNOWN)

    def _normalize_lighting(
        self,
        image: ImageArray,
        skin_mask: MaskArray,
    ) -> ImageArray:
        """
        Mild lighting normalization.

        This avoids over-normalizing because PIH-like marks are often subtle.
        """

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_channel)

        if np.any(skin_mask > 0):
            blur = cv2.GaussianBlur(l_eq, (0, 0), sigmaX=25, sigmaY=25)
            corrected = cv2.addWeighted(l_eq, 1.12, blur, -0.12, 6)
            l_eq = np.where(skin_mask > 0, corrected, l_eq).astype(np.uint8)

        merged = cv2.merge([l_eq, a_channel, b_channel])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def _local_baseline(
        self,
        channel: np.ndarray,
        skin_mask: MaskArray,
    ) -> np.ndarray:
        radius = max(3, int(self.config.local_baseline_radius_px))
        kernel_size = radius * 2 + 1

        channel_f = channel.astype(np.float32)
        skin_f = (skin_mask > 0).astype(np.float32)

        weighted = cv2.GaussianBlur(channel_f * skin_f, (kernel_size, kernel_size), 0)
        weights = cv2.GaussianBlur(skin_f, (kernel_size, kernel_size), 0)

        baseline = weighted / np.maximum(weights, 1e-6)

        if np.any(skin_mask > 0):
            fallback = float(np.median(channel_f[skin_mask > 0]))
        else:
            fallback = float(np.median(channel_f))

        baseline = np.where(weights > 1e-4, baseline, fallback)

        return baseline.astype(np.float32)

    def _thresholds_for_skin_type(
        self,
        skin_type: FitzpatrickSkinType,
    ) -> Dict[str, float]:
        """
        Adjust thresholds for medium/deeper skin tones.

        Deeper skin PIH may have lower contrast but meaningful brown/purple-gray
        deviation.
        """

        if skin_type in (FitzpatrickSkinType.TYPE_V, FitzpatrickSkinType.TYPE_VI):
            return {
                "dark_delta_l_min": max(3.3, self.config.dark_delta_l_min - 1.7),
                "brown_delta_l_min": 3.2,
                "purple_delta_l_min": 3.0,
                "chroma_dark_delta_l_min": 3.0,
                "hsv_v_delta_min": max(4.8, self.config.hsv_v_delta_min - 2.0),
                "chroma_delta_min": max(1.5, self.config.chroma_delta_min - 0.5),
                "strong_dark_delta_l": 10.0,
                "brown_min_saturation": 16.0,
                "purple_min_saturation": 8.0,
                "purple_max_saturation": 118.0,
            }

        if skin_type in (FitzpatrickSkinType.TYPE_III, FitzpatrickSkinType.TYPE_IV):
            return {
                "dark_delta_l_min": self.config.dark_delta_l_min,
                "brown_delta_l_min": 4.3,
                "purple_delta_l_min": 3.8,
                "chroma_dark_delta_l_min": 4.0,
                "hsv_v_delta_min": self.config.hsv_v_delta_min,
                "chroma_delta_min": self.config.chroma_delta_min,
                "strong_dark_delta_l": 12.0,
                "brown_min_saturation": 18.0,
                "purple_min_saturation": 9.0,
                "purple_max_saturation": 125.0,
            }

        return {
            "dark_delta_l_min": self.config.dark_delta_l_min + 1.0,
            "brown_delta_l_min": 5.4,
            "purple_delta_l_min": 5.0,
            "chroma_dark_delta_l_min": 5.0,
            "hsv_v_delta_min": self.config.hsv_v_delta_min + 1.0,
            "chroma_delta_min": self.config.chroma_delta_min,
            "strong_dark_delta_l": 14.0,
            "brown_min_saturation": 22.0,
            "purple_min_saturation": 12.0,
            "purple_max_saturation": 135.0,
        }

    # -------------------------------------------------------------------------
    # Candidate extraction and suppression
    # -------------------------------------------------------------------------

    def _suppress_false_positives(
        self,
        image: ImageArray,
        lab: ImageArray,
        hsv: ImageArray,
        candidate_mask: MaskArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        mask = candidate_mask.copy()

        if self.config.suppress_active_redness:
            mask = self._suppress_active_redness(lab, hsv, mask, skin_mask)

        if self.config.suppress_broad_shadows:
            mask = self._suppress_broad_shadows(hsv, mask, skin_mask)

        if self.config.suppress_beard_follicles:
            mask = self._suppress_beard_follicles(image, mask, skin_mask)

        if self.config.suppress_large_moles:
            mask = self._suppress_large_round_dark_regions(hsv, mask)

        return mask

    def _suppress_active_redness(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        mask: MaskArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        a_channel = lab[:, :, 1].astype(np.float32)
        hue = hsv[:, :, 0].astype(np.float32)
        saturation = hsv[:, :, 1].astype(np.float32)

        if np.any(skin_mask > 0):
            a_threshold = float(np.percentile(a_channel[skin_mask > 0], 86))
        else:
            a_threshold = float(np.percentile(a_channel, 86))

        red_like = (
            (((hue <= 8) | (hue >= 170)) & (saturation > 45))
            | (a_channel > a_threshold)
        )

        cleaned = mask.copy()
        cleaned[red_like] = 0
        return cleaned

    def _suppress_broad_shadows(
        self,
        hsv: ImageArray,
        mask: MaskArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        value = hsv[:, :, 2].astype(np.uint8)

        block_size = self._odd(self.config.adaptive_block_size)

        shadow = cv2.adaptiveThreshold(
            value,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            self.config.adaptive_c,
        )

        shadow = cv2.bitwise_and(shadow, skin_mask)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            shadow,
            connectivity=8,
        )

        image_area = value.shape[0] * value.shape[1]
        broad_shadow = np.zeros_like(mask)

        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area > image_area * self.config.shadow_component_area_ratio:
                broad_shadow[labels == label_id] = 255

        if not np.any(broad_shadow > 0):
            return mask

        cleaned = mask.copy()
        cleaned[broad_shadow > 0] = 0
        return cleaned

    def _suppress_beard_follicles(
        self,
        image: ImageArray,
        mask: MaskArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, blackhat_kernel)

        valid_pixels = blackhat[skin_mask > 0] if np.any(skin_mask > 0) else blackhat
        threshold = int(np.percentile(valid_pixels, 92)) if valid_pixels.size else 35

        _, follicle_like = cv2.threshold(
            blackhat,
            threshold,
            255,
            cv2.THRESH_BINARY,
        )

        follicle_like = cv2.bitwise_and(follicle_like, skin_mask)

        density = cv2.blur(
            (follicle_like > 0).astype(np.float32),
            (25, 25),
        )

        dense_region = (density > 0.08).astype(np.uint8) * 255

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )

        cleaned = mask.copy()

        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            width = int(stats[label_id, cv2.CC_STAT_WIDTH])
            height = int(stats[label_id, cv2.CC_STAT_HEIGHT])

            component = labels == label_id
            overlap = np.count_nonzero(dense_region[component] > 0) / max(
                1,
                np.count_nonzero(component),
            )

            if area <= 22 and width <= 9 and height <= 9 and overlap > 0.42:
                cleaned[component] = 0

        return cleaned

    def _suppress_large_round_dark_regions(
        self,
        hsv: ImageArray,
        mask: MaskArray,
    ) -> MaskArray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )

        cleaned = mask.copy()

        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            x = int(stats[label_id, cv2.CC_STAT_LEFT])
            y = int(stats[label_id, cv2.CC_STAT_TOP])
            width = int(stats[label_id, cv2.CC_STAT_WIDTH])
            height = int(stats[label_id, cv2.CC_STAT_HEIGHT])

            if area < 90:
                continue

            aspect = max(width, height) / max(1.0, min(width, height))

            component = labels == label_id
            saturation_mean = float(np.mean(hsv[:, :, 1][component]))
            value_mean = float(np.mean(hsv[:, :, 2][component]))

            if aspect < 1.7 and saturation_mean < 70 and value_mean < 95:
                cleaned[component] = 0

        return cleaned

    def _clean_mask(self, mask: MaskArray) -> MaskArray:
        small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mid_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, mid_kernel, iterations=1)

        return cleaned

    def _extract_candidates(
        self,
        candidate_mask: MaskArray,
        lab: ImageArray,
        hsv: ImageArray,
        baseline_l: np.ndarray,
        baseline_a: np.ndarray,
        baseline_b: np.ndarray,
        delta_l: np.ndarray,
        delta_a: np.ndarray,
        delta_b: np.ndarray,
        facial_region_masks: Mapping[str, MaskArray],
        image_shape: Tuple[int, int],
        fitzpatrick_skin_type: FitzpatrickSkinType,
    ) -> List[PIHCandidate]:

        height, width = image_shape
        image_area = height * width
        max_area = int(image_area * self.config.max_component_area_ratio)

        contours, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates: List[PIHCandidate] = []

        for contour in contours:
            contour_area = float(cv2.contourArea(contour))

            if contour_area < self.config.min_component_area_px:
                continue

            x, y, bbox_w, bbox_h = cv2.boundingRect(contour)
            x2 = x + bbox_w
            y2 = y + bbox_h

            component_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(component_mask, [contour], -1, 255, thickness=-1)

            component_pixels = component_mask > 0
            area_px = int(np.count_nonzero(component_pixels))

            if area_px < self.config.min_component_area_px:
                continue

            if area_px > max_area:
                continue

            aspect_ratio = max(bbox_w, bbox_h) / max(1.0, min(bbox_w, bbox_h))

            if aspect_ratio > self.config.max_aspect_ratio:
                continue

            perimeter = float(cv2.arcLength(contour, True))
            circularity = 4.0 * math.pi * contour_area / max(perimeter * perimeter, 1e-6)

            if circularity < self.config.min_circularity:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                center_x = x + bbox_w // 2
                center_y = y + bbox_h // 2
            else:
                center_x = int(moments["m10"] / moments["m00"])
                center_y = int(moments["m01"] / moments["m00"])

            mean_lab = tuple(
                float(np.mean(lab[:, :, channel][component_pixels]))
                for channel in range(3)
            )

            mean_hsv = tuple(
                float(np.mean(hsv[:, :, channel][component_pixels]))
                for channel in range(3)
            )

            baseline_lab = (
                float(np.mean(baseline_l[component_pixels])),
                float(np.mean(baseline_a[component_pixels])),
                float(np.mean(baseline_b[component_pixels])),
            )

            mean_delta_l = float(np.mean(delta_l[component_pixels]))
            mean_delta_a = float(np.mean(delta_a[component_pixels]))
            mean_delta_b = float(np.mean(delta_b[component_pixels]))

            delta_e = float(
                math.sqrt(
                    mean_delta_l * mean_delta_l
                    + mean_delta_a * mean_delta_a
                    + mean_delta_b * mean_delta_b
                )
            )

            color_family = self._classify_color_family(
                hue=mean_hsv[0],
                saturation=mean_hsv[1],
                delta_l=mean_delta_l,
                delta_b=mean_delta_b,
            )

            fp_risk = self._false_positive_risk(
                area_px=area_px,
                circularity=circularity,
                aspect_ratio=aspect_ratio,
                mean_lab=mean_lab,
                mean_hsv=mean_hsv,
                delta_l=mean_delta_l,
                delta_e=delta_e,
            )

            severity = self._candidate_severity(
                area_px=area_px,
                delta_l=mean_delta_l,
                delta_e=delta_e,
                color_family=color_family,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
                false_positive_risk=fp_risk,
            )

            confidence = self._candidate_confidence(
                severity=severity,
                delta_l=mean_delta_l,
                delta_e=delta_e,
                circularity=circularity,
                false_positive_risk=fp_risk,
            )

            if confidence < 0.18:
                continue

            radius = math.sqrt(area_px / math.pi)
            region = self._region_for_point((center_x, center_y), facial_region_masks)

            candidates.append(
                PIHCandidate(
                    candidate_id=0,
                    bbox=(int(x), int(y), int(x2), int(y2)),
                    center=(int(center_x), int(center_y)),
                    area_px=int(area_px),
                    radius_px=float(radius),
                    contour_area_px=float(contour_area),
                    circularity=float(circularity),
                    aspect_ratio=float(aspect_ratio),
                    mean_lab=mean_lab,
                    baseline_lab=baseline_lab,
                    delta_l=float(mean_delta_l),
                    delta_a=float(mean_delta_a),
                    delta_b=float(mean_delta_b),
                    delta_e=float(delta_e),
                    hsv_hue=float(mean_hsv[0]),
                    hsv_saturation=float(mean_hsv[1]),
                    hsv_value=float(mean_hsv[2]),
                    color_family=color_family.value,
                    region=region,
                    acne_association_score=0.0,
                    severity_0_100=float(severity),
                    confidence_0_1=float(confidence),
                    false_positive_risk=fp_risk,
                )
            )

        candidates.sort(
            key=lambda item: (
                item.confidence_0_1,
                item.severity_0_100,
                item.area_px,
            ),
            reverse=True,
        )

        for index, candidate in enumerate(candidates, start=1):
            candidate.candidate_id = index

        return candidates

    def _classify_color_family(
        self,
        hue: float,
        saturation: float,
        delta_l: float,
        delta_b: float,
    ) -> PIHColorFamily:

        if (
            self.config.brown_hue_min <= hue <= self.config.brown_hue_max
            and saturation >= 16
        ):
            return PIHColorFamily.BROWN_RESIDUAL

        if (
            self.config.purple_gray_hue_min <= hue <= self.config.purple_gray_hue_max
            and 8 <= saturation <= 130
        ):
            return PIHColorFamily.PURPLE_GRAY_RESIDUAL

        if delta_l >= 10 and saturation < 38:
            return PIHColorFamily.GRAY_BROWN_DARK

        if delta_b > 2:
            return PIHColorFamily.BROWN_TONE_DEVIATION

        return PIHColorFamily.DARK_COLOR_DEVIATION

    def _false_positive_risk(
        self,
        area_px: int,
        circularity: float,
        aspect_ratio: float,
        mean_lab: Tuple[float, float, float],
        mean_hsv: Tuple[float, float, float],
        delta_l: float,
        delta_e: float,
    ) -> Dict[str, float]:

        hue, saturation, value = mean_hsv
        _, a_value, _ = mean_lab

        mole_risk = 0.0
        freckle_risk = 0.0
        active_redness_risk = 0.0
        shadow_risk = 0.0
        follicle_risk = 0.0

        if area_px > 85 and circularity > 0.55 and delta_l > 15 and saturation < 60:
            mole_risk = min(1.0, (delta_l - 9.0) / 25.0)

        if area_px < 24 and circularity > 0.45 and delta_l > 7:
            freckle_risk = 0.35

        if ((hue <= 8 or hue >= 170) and saturation > 45) or a_value > 150:
            active_redness_risk = min(1.0, saturation / 120.0)

        if delta_l > 8 and saturation < 14 and delta_e < 12:
            shadow_risk = 0.55

        if area_px <= 20 and circularity > 0.35 and saturation < 42:
            follicle_risk = 0.40

        if aspect_ratio > 4.0:
            shadow_risk = max(shadow_risk, 0.35)

        return {
            "mole": float(np.clip(mole_risk, 0.0, 1.0)),
            "freckle": float(np.clip(freckle_risk, 0.0, 1.0)),
            "active_redness": float(np.clip(active_redness_risk, 0.0, 1.0)),
            "shadow": float(np.clip(shadow_risk, 0.0, 1.0)),
            "beard_follicle": float(np.clip(follicle_risk, 0.0, 1.0)),
        }

    def _candidate_severity(
        self,
        area_px: int,
        delta_l: float,
        delta_e: float,
        color_family: PIHColorFamily,
        fitzpatrick_skin_type: FitzpatrickSkinType,
        false_positive_risk: Mapping[str, float],
    ) -> float:

        area_score = self._soft_score(area_px, soft_max=95.0, scale=35.0)
        contrast_score = self._soft_score(delta_l, soft_max=22.0, scale=38.0)
        color_score = self._soft_score(delta_e, soft_max=26.0, scale=27.0)

        severity = area_score + contrast_score + color_score

        if color_family in {
            PIHColorFamily.BROWN_RESIDUAL,
            PIHColorFamily.PURPLE_GRAY_RESIDUAL,
            PIHColorFamily.GRAY_BROWN_DARK,
        }:
            severity += 5.0

        if fitzpatrick_skin_type in {
            FitzpatrickSkinType.TYPE_IV,
            FitzpatrickSkinType.TYPE_V,
            FitzpatrickSkinType.TYPE_VI,
        }:
            severity += 3.0

        max_risk = max(false_positive_risk.values(), default=0.0)
        severity -= 18.0 * max_risk

        return float(np.clip(severity, 0.0, 100.0))

    def _candidate_confidence(
        self,
        severity: float,
        delta_l: float,
        delta_e: float,
        circularity: float,
        false_positive_risk: Mapping[str, float],
    ) -> float:

        evidence = (
            0.35 * min(1.0, severity / 70.0)
            + 0.25 * min(1.0, delta_l / 18.0)
            + 0.20 * min(1.0, delta_e / 24.0)
            + 0.20 * min(1.0, max(0.0, circularity) / 0.75)
        )

        max_risk = max(false_positive_risk.values(), default=0.0)
        confidence = evidence * (1.0 - 0.55 * max_risk)

        return float(np.clip(confidence, 0.0, 1.0))

    # -------------------------------------------------------------------------
    # Scoring helpers
    # -------------------------------------------------------------------------

    def _calculate_region_density(
        self,
        candidates: Sequence[PIHCandidate],
        pih_mask: MaskArray,
        skin_mask: MaskArray,
        facial_region_masks: Mapping[str, MaskArray],
        image_shape: Tuple[int, int],
    ) -> Dict[str, Dict[str, float]]:

        regions: Mapping[str, MaskArray]

        if facial_region_masks:
            regions = facial_region_masks
        else:
            regions = {"global_skin": skin_mask}

        output: Dict[str, Dict[str, float]] = {}

        for region_name, region_mask in regions.items():
            valid_region = cv2.bitwise_and(region_mask, skin_mask)
            region_area = max(1, int(np.count_nonzero(valid_region)))

            region_candidates = [
                candidate
                for candidate in candidates
                if self._point_inside_mask(candidate.center, valid_region)
            ]

            affected_area = int(
                np.count_nonzero(cv2.bitwise_and(pih_mask, valid_region))
            )

            count = len(region_candidates)
            density = count / region_area * 1000.0
            affected_percent = affected_area / region_area * 100.0

            mean_severity = (
                float(np.mean([item.severity_0_100 for item in region_candidates]))
                if region_candidates
                else 0.0
            )

            mean_confidence = (
                float(np.mean([item.confidence_0_1 for item in region_candidates]))
                if region_candidates
                else 0.0
            )

            output[str(region_name)] = {
                "candidate_count": int(count),
                "density_per_1000_skin_px": round(float(density), 4),
                "affected_area_percent": round(float(affected_percent), 4),
                "mean_severity_0_100": round(float(mean_severity), 2),
                "mean_confidence_0_1": round(float(mean_confidence), 4),
            }

        return output

    def _global_confidence(
        self,
        candidate_count: int,
        mean_candidate_confidence: float,
        affected_area_percent: float,
        skin_area_px: int,
        region_density: Mapping[str, Mapping[str, float]],
    ) -> float:

        if candidate_count == 0:
            return 0.72

        count_stability = min(1.0, candidate_count / 12.0)
        area_stability = min(1.0, affected_area_percent / 1.5)
        skin_area_quality = min(1.0, skin_area_px / 40000.0)

        non_empty_regions = sum(
            1
            for metrics in region_density.values()
            if metrics.get("candidate_count", 0) > 0
        )

        region_support = min(1.0, non_empty_regions / 3.0)

        confidence = (
            0.45 * mean_candidate_confidence
            + 0.20 * count_stability
            + 0.15 * area_stability
            + 0.10 * skin_area_quality
            + 0.10 * region_support
        )

        return float(np.clip(confidence, 0.05, 0.96))

    def _longitudinal_compare(
        self,
        previous_analysis: Optional[Mapping[str, Any]],
        current_likelihood: float,
        current_count: int,
        current_affected_area_percent: float,
    ) -> Optional[Dict[str, Any]]:

        if not self.config.enable_longitudinal_tracking_hook:
            return None

        if not previous_analysis:
            return None

        try:
            previous_likelihood = float(
                previous_analysis.get("pih_likelihood_0_100", 0.0)
            )
            previous_count = int(previous_analysis.get("pih_count_estimate", 0))
            previous_area = float(previous_analysis.get("affected_area_percent", 0.0))

            likelihood_delta = current_likelihood - previous_likelihood
            count_delta = current_count - previous_count
            area_delta = current_affected_area_percent - previous_area

            if likelihood_delta <= -8.0 or area_delta <= -0.5:
                trend = "appears_reduced"
            elif likelihood_delta >= 8.0 or area_delta >= 0.5:
                trend = "appears_increased"
            else:
                trend = "appears_stable"

            return {
                "trend": trend,
                "likelihood_delta": round(float(likelihood_delta), 3),
                "count_delta": int(count_delta),
                "affected_area_percent_delta": round(float(area_delta), 4),
                "note": (
                    "This is an AI-estimated visual trend, not a clinical assessment."
                ),
            }

        except Exception as exc:
            self.logger.warning(
                "Longitudinal tracking comparison failed",
                extra={"error": str(exc)},
            )
            return None

    def _likelihood_level(self, likelihood: float) -> PIHLikelihoodLevel:
        if likelihood < 15:
            return PIHLikelihoodLevel.VERY_LOW
        if likelihood < 35:
            return PIHLikelihoodLevel.LOW
        if likelihood < 60:
            return PIHLikelihoodLevel.MODERATE
        if likelihood < 80:
            return PIHLikelihoodLevel.HIGH
        return PIHLikelihoodLevel.VERY_HIGH

    def _build_explanation(
        self,
        likelihood: float,
        likelihood_level: PIHLikelihoodLevel,
        candidate_count: int,
        affected_area_percent: float,
        acne_association_score: float,
        skin_type: FitzpatrickSkinType,
        used_acne: bool,
    ) -> str:

        acne_text = (
            f" Acne proximity contributed to the estimate with an association score "
            f"of {acne_association_score:.2f}."
            if used_acne
            else " No acne detection input was provided, so acne-to-mark association was limited."
        )

        return (
            f"The image shows {likelihood_level.value.replace('_', ' ')} "
            f"PIH-like visual indicator likelihood ({likelihood:.1f}/100). "
            f"The estimate is based on {candidate_count} small dark, brown, or "
            f"purple-gray residual-looking candidate marks, local skin-baseline "
            f"comparison in LAB/HSV color spaces, and {affected_area_percent:.2f}% "
            f"estimated affected skin-mask area. Thresholds were adjusted for "
            f"Fitzpatrick skin type {skin_type.value}. The detector also applied "
            f"filters for active redness, broad shadows, mole/freckle-like regions, "
            f"and beard-follicle-like dots."
            f"{acne_text} This is not a diagnosis; it is an AI-estimated visual "
            f"indicator report."
        )

    # -------------------------------------------------------------------------
    # Geometry and utility helpers
    # -------------------------------------------------------------------------

    def _parse_bbox(
        self,
        detection: Mapping[str, Any],
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Optional[BBox]:

        raw = (
            detection.get("bbox")
            or detection.get("box")
            or detection.get("xyxy")
            or detection.get("bounding_box")
        )

        if raw is None:
            return None

        if isinstance(raw, Mapping):
            values = [
                raw.get("x1", raw.get("xmin", raw.get("left"))),
                raw.get("y1", raw.get("ymin", raw.get("top"))),
                raw.get("x2", raw.get("xmax", raw.get("right"))),
                raw.get("y2", raw.get("ymax", raw.get("bottom"))),
            ]
        else:
            values = list(raw)

        if len(values) != 4 or any(value is None for value in values):
            return None

        x1, y1, x2, y2 = [int(round(float(value))) for value in values]

        if width is not None:
            x1 = int(np.clip(x1, 0, width - 1))
            x2 = int(np.clip(x2, 0, width - 1))

        if height is not None:
            y1 = int(np.clip(y1, 0, height - 1))
            y2 = int(np.clip(y2, 0, height - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def _expand_bbox(
        self,
        bbox: BBox,
        ratio: float,
        width: Optional[int],
        height: Optional[int],
    ) -> BBox:

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0

        box_width = (x2 - x1) * ratio
        box_height = (y2 - y1) * ratio

        new_x1 = int(round(center_x - box_width / 2.0))
        new_y1 = int(round(center_y - box_height / 2.0))
        new_x2 = int(round(center_x + box_width / 2.0))
        new_y2 = int(round(center_y + box_height / 2.0))

        if width is not None:
            new_x1 = int(np.clip(new_x1, 0, width - 1))
            new_x2 = int(np.clip(new_x2, 0, width - 1))

        if height is not None:
            new_y1 = int(np.clip(new_y1, 0, height - 1))
            new_y2 = int(np.clip(new_y2, 0, height - 1))

        return new_x1, new_y1, new_x2, new_y2

    def _point_in_bbox(self, point: Point, bbox: BBox) -> bool:
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def _point_inside_mask(self, point: Point, mask: MaskArray) -> bool:
        x, y = point
        height, width = mask.shape[:2]

        if x < 0 or y < 0 or x >= width or y >= height:
            return False

        return bool(mask[y, x] > 0)

    def _region_for_point(
        self,
        point: Point,
        facial_region_masks: Mapping[str, MaskArray],
    ) -> Optional[str]:

        for region_name, region_mask in facial_region_masks.items():
            if self._point_inside_mask(point, region_mask):
                return str(region_name)

        return None

    def _distance(self, p1: Point, p2: Point) -> float:
        return float(math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))

    def _soft_score(
        self,
        value: float,
        soft_max: float,
        scale: float = 100.0,
    ) -> float:

        if soft_max <= 0:
            return 0.0

        score = scale * (1.0 - math.exp(-max(0.0, float(value)) / soft_max))
        return float(np.clip(score, 0.0, scale))

    def _odd(self, value: int) -> int:
        value = int(max(3, value))
        return value if value % 2 == 1 else value + 1

    def _error_response(
        self,
        error: str,
        request_id: str,
        processing_time_ms: float,
    ) -> Dict[str, Any]:

        return {
            "pih_likelihood_0_100": 0.0,
            "pih_likelihood_level": PIHLikelihoodLevel.VERY_LOW.value,
            "pih_count_estimate": 0,
            "affected_area_percent": 0.0,
            "confidence": 0.0,
            "acne_to_pih_association_score": 0.0,
            "region_density": {},
            "candidate_points": [],
            "lesion_level_severity": [],
            "pih_mask_available": False,
            "overlay_available": False,
            "explanation": (
                "PIH-like visual indicator analysis could not be completed. "
                "No diagnosis or clinical conclusion is provided."
            ),
            "metadata": {
                "request_id": request_id,
                "analysis_type": "PIH-like visual indicators",
                "diagnosis": False,
                "clinical_claim": False,
                "error": error,
                "processing_time_ms": processing_time_ms,
                "engine": "classical_cv",
                "deep_model_used": False,
                "version": "2.0.0",
            },
        }


# =============================================================================
# Convenience wrapper
# =============================================================================

def analyze_pih(
    image: ImageArray,
    acne_detections: Optional[Sequence[Mapping[str, Any]]] = None,
    skin_mask: Optional[MaskArray] = None,
    facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
    fitzpatrick_skin_type: Optional[Union[str, FitzpatrickSkinType]] = None,
    pigmentation_mask: Optional[MaskArray] = None,
    previous_analysis: Optional[Mapping[str, Any]] = None,
    request_id: Optional[str] = None,
    return_arrays: bool = False,
    config: Optional[PIHDetectorConfig] = None,
) -> Dict[str, Any]:
    detector = PIHDetector(config=config)

    return detector.analyze(
        image=image,
        acne_detections=acne_detections,
        skin_mask=skin_mask,
        facial_region_masks=facial_region_masks,
        fitzpatrick_skin_type=fitzpatrick_skin_type,
        pigmentation_mask=pigmentation_mask,
        previous_analysis=previous_analysis,
        request_id=request_id,
        return_arrays=return_arrays,
    )
