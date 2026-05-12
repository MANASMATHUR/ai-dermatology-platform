"""
melasma_detector.py
===================

Production-grade melasma-like visual indicator detector for an AI dermatology platform.

Purpose:
Detect melasma-like pigmentation patterns from facial skin images using classical
computer vision, region-aware scoring, symmetry analysis, and false-positive reduction.

Important:
This module does NOT diagnose melasma.
It only reports AI-estimated melasma-like visual indicators.

Expected input:
- OpenCV BGR image as np.ndarray
- Optional skin mask
- Optional facial region masks
- Optional pigmentation mask from PigmentationDetector
- Optional Fitzpatrick skin type

Author: AI Dermatology Platform
"""

from __future__ import annotations

import base64
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

MELASMA_TARGET_REGIONS = (
    "forehead",
    "left_cheek",
    "right_cheek",
    "upper_lip",
    "nose_bridge",
)

GENERAL_FACE_REGIONS = (
    "forehead",
    "left_cheek",
    "right_cheek",
    "upper_lip",
    "nose_bridge",
    "chin",
    "jawline",
)

FALSE_POSITIVE_REGION_NAMES = (
    "hair",
    "beard",
    "moustache",
    "mustache",
    "eyebrows",
    "eyes",
    "lips",
    "nostrils",
    "background",
)


# =============================================================================
# Enums
# =============================================================================

class MelasmaSeverity(str, Enum):
    UNLIKELY = "unlikely"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


# =============================================================================
# Config
# =============================================================================

@dataclass(frozen=True)
class MelasmaDetectorConfig:
    """
    Configuration for MelasmaDetector.

    Thresholds are practical defaults for a classical-CV baseline.
    They should be tuned using your own validated dataset.
    """

    min_image_size_px: int = 128

    # Candidate detection thresholds
    min_patch_area_px: int = 80
    max_patch_area_fraction: float = 0.22

    lab_l_darkening_threshold: float = 7.5
    lab_b_brown_shift_threshold: float = 3.5
    lab_a_warm_shift_threshold: float = 1.5

    adaptive_threshold_block_size: int = 45
    adaptive_threshold_c: int = 4

    # Shape filtering
    min_patch_solidity: float = 0.32
    min_patch_extent: float = 0.16
    max_small_patch_circularity: float = 0.90
    small_round_patch_area_px: int = 140

    # Morphology
    open_kernel_size: int = 3
    close_kernel_size: int = 7
    close_iterations: int = 2

    # False positive reduction
    very_dark_l_threshold: float = 42.0
    dark_region_v_threshold: float = 90.0
    hair_like_s_threshold: float = 35.0
    upper_lip_shadow_l_threshold: float = 52.0
    shadow_gradient_percentile: float = 92.0
    shadow_gradient_min_threshold: float = 28.0

    # Scoring weights
    affected_area_weight: float = 0.22
    symmetry_weight: float = 0.28
    bilateral_cheek_weight: float = 0.20
    region_distribution_weight: float = 0.18
    color_consistency_weight: float = 0.12

    # Quality scoring
    blur_reference_variance: float = 130.0
    lighting_std_reference: float = 75.0

    # Output
    include_patch_details: bool = True
    include_visual_outputs: bool = False
    encode_visual_outputs_base64: bool = True
    overlay_alpha: float = 0.42

    # Safety
    fail_soft: bool = True
    enable_debug_metrics: bool = False

    def __post_init__(self) -> None:
        if self.min_image_size_px < 64:
            raise ValueError("min_image_size_px must be >= 64.")
        if self.min_patch_area_px < 1:
            raise ValueError("min_patch_area_px must be positive.")
        if not 0.01 <= self.max_patch_area_fraction <= 0.80:
            raise ValueError("max_patch_area_fraction must be between 0.01 and 0.80.")
        if self.adaptive_threshold_block_size < 3:
            raise ValueError("adaptive_threshold_block_size must be >= 3.")
        if self.overlay_alpha < 0 or self.overlay_alpha > 1:
            raise ValueError("overlay_alpha must be between 0 and 1.")


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass
class PatchFeature:
    patch_id: int
    area_px: int
    bbox_xyxy: Tuple[int, int, int, int]
    centroid_xy: Tuple[float, float]
    region: str
    mean_lab: Tuple[float, float, float]
    mean_hsv: Tuple[float, float, float]
    relative_l_darkening: float
    relative_b_brown_shift: float
    relative_a_warm_shift: float
    solidity: float
    circularity: float
    extent: float
    aspect_ratio: float
    confidence: float

    def to_json(self) -> Dict[str, Any]:
        return {
            "patch_id": int(self.patch_id),
            "area_px": int(self.area_px),
            "bbox_xyxy": [int(v) for v in self.bbox_xyxy],
            "centroid_xy": [float(self.centroid_xy[0]), float(self.centroid_xy[1])],
            "region": str(self.region),
            "mean_lab": [round(float(v), 4) for v in self.mean_lab],
            "mean_hsv": [round(float(v), 4) for v in self.mean_hsv],
            "relative_l_darkening": round(float(self.relative_l_darkening), 4),
            "relative_b_brown_shift": round(float(self.relative_b_brown_shift), 4),
            "relative_a_warm_shift": round(float(self.relative_a_warm_shift), 4),
            "solidity": round(float(self.solidity), 4),
            "circularity": round(float(self.circularity), 4),
            "extent": round(float(self.extent), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class CandidatePatchResult:
    candidate_mask: np.ndarray
    patches: List[PatchFeature]
    baseline_lab: Tuple[float, float, float]
    candidate_area_percentage: float


# =============================================================================
# Main Detector
# =============================================================================

class MelasmaDetector:
    """
    Detects AI-estimated melasma-like visual pigmentation indicators.

    This class uses:
    - LAB color analysis
    - HSV color sanity checks
    - skin-tone-relative pigmentation deviation
    - patch morphology
    - cheek symmetry
    - region-aware scoring
    - false-positive reduction for hair, beard, moustache, shadows, freckles, acne PIH
    """

    def __init__(
        self,
        config: Optional[MelasmaDetectorConfig] = None,
        foundation_model_adapter: Optional[Any] = None,
    ) -> None:
        self.config = config or MelasmaDetectorConfig()
        self.foundation_model_adapter = foundation_model_adapter
        self.logger = logger.getChild(self.__class__.__name__)

    # =========================================================================
    # Public API
    # =========================================================================

    def analyze(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray] = None,
        facial_region_masks: Optional[Mapping[str, np.ndarray]] = None,
        fitzpatrick_skin_type: Optional[int] = None,
        pigmentation_mask: Optional[np.ndarray] = None,
        lighting_metadata: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run full melasma-like visual indicator analysis.

        Returns JSON-safe dictionary.
        """
        started = time.perf_counter()

        try:
            image = self._validate_image(image)
            height, width = image.shape[:2]

            fitzpatrick_skin_type = self._validate_fitzpatrick(fitzpatrick_skin_type)

            self.logger.info(
                "Starting melasma-like visual indicator analysis",
                extra={
                    "request_id": request_id,
                    "height": height,
                    "width": width,
                    "fitzpatrick_skin_type": fitzpatrick_skin_type,
                },
            )

            skin_mask_u8 = self._prepare_mask(
                mask=skin_mask,
                image_shape=(height, width),
                fallback_full=True,
                name="skin_mask",
            )

            region_masks = self._prepare_region_masks(
                image_shape=(height, width),
                skin_mask=skin_mask_u8,
                facial_region_masks=facial_region_masks,
            )

            pigmentation_mask_u8 = self._prepare_mask(
                mask=pigmentation_mask,
                image_shape=(height, width),
                fallback_full=False,
                name="pigmentation_mask",
            )

            quality = self._estimate_image_quality(
                image=image,
                skin_mask=skin_mask_u8,
                lighting_metadata=lighting_metadata,
            )

            patch_result = self.detect_candidate_patches(
                image=image,
                skin_mask=skin_mask_u8,
                facial_region_masks=region_masks,
                pigmentation_mask=pigmentation_mask_u8,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
            )

            symmetry_score = self.calculate_symmetry_score(
                candidate_mask=patch_result.candidate_mask,
                facial_region_masks=region_masks,
            )

            bilateral_cheek_similarity = self._calculate_bilateral_cheek_similarity(
                candidate_mask=patch_result.candidate_mask,
                facial_region_masks=region_masks,
            )

            patch_distribution = self._calculate_patch_distribution(
                candidate_mask=patch_result.candidate_mask,
                patches=patch_result.patches,
                facial_region_masks=region_masks,
            )

            region_likelihood = self._calculate_region_likelihood(
                candidate_mask=patch_result.candidate_mask,
                patches=patch_result.patches,
                facial_region_masks=region_masks,
                symmetry_score=symmetry_score,
            )

            likelihood, confidence, severity = self.score_melasma_likelihood(
                candidate_mask=patch_result.candidate_mask,
                patches=patch_result.patches,
                facial_region_masks=region_masks,
                patch_distribution=patch_distribution,
                region_likelihood=region_likelihood,
                symmetry_score=symmetry_score,
                bilateral_cheek_similarity=bilateral_cheek_similarity,
                quality_metrics=quality,
            )

            affected_regions = [
                region
                for region, metrics in region_likelihood.items()
                if metrics["likelihood_0_100"] >= 30.0
            ]

            recommended_next_analysis = self._build_recommended_next_analysis(
                severity=severity,
                confidence=confidence,
                affected_regions=affected_regions,
                quality_metrics=quality,
            )

            explanation = self._build_explanation(
                likelihood=likelihood,
                severity=severity,
                confidence=confidence,
                symmetry_score=symmetry_score,
                bilateral_cheek_similarity=bilateral_cheek_similarity,
                patches=patch_result.patches,
                affected_regions=affected_regions,
                quality_metrics=quality,
            )

            response: Dict[str, Any] = {
                "analysis_type": "melasma_like_visual_indicators",
                "request_id": request_id,
                "disclaimer": (
                    "This is not a medical diagnosis. This result only describes "
                    "AI-estimated melasma-like visual pigmentation indicators from the image."
                ),
                "melasma_likelihood_0_100": round(float(likelihood), 2),
                "severity_level": severity.value,
                "affected_regions": affected_regions,
                "symmetry_score": round(float(symmetry_score), 4),
                "bilateral_cheek_similarity": round(float(bilateral_cheek_similarity), 4),
                "confidence": round(float(confidence), 4),
                "candidate_patch_count": int(len(patch_result.patches)),
                "candidate_area_percentage": round(
                    float(patch_result.candidate_area_percentage),
                    4,
                ),
                "patch_distribution": patch_distribution,
                "region_wise_melasma_likelihood": region_likelihood,
                "image_quality": quality,
                "recommended_next_analysis": recommended_next_analysis,
                "explanation": explanation,
                "modeling_notes": {
                    "current_method": "classical_computer_vision",
                    "diagnosis_claim": False,
                    "foundation_model_used": False,
                    "future_integration_ready": True,
                    "future_model_hook": (
                        "foundation_model_adapter can be connected later for MONET / "
                        "Google Health Derm Foundation-style embeddings."
                    ),
                },
                "processing_time_ms": round(
                    float((time.perf_counter() - started) * 1000.0),
                    2,
                ),
            }

            if self.config.include_patch_details:
                response["candidate_patches"] = [
                    patch.to_json() for patch in patch_result.patches
                ]

            if self.config.include_visual_outputs:
                response["visual_outputs"] = self._build_visual_outputs(
                    image=image,
                    candidate_mask=patch_result.candidate_mask,
                )

            if self.config.enable_debug_metrics:
                response["debug_metrics"] = {
                    "baseline_lab": [
                        round(float(v), 4) for v in patch_result.baseline_lab
                    ],
                    "skin_mask_area_px": int(np.count_nonzero(skin_mask_u8)),
                    "candidate_mask_area_px": int(
                        np.count_nonzero(patch_result.candidate_mask)
                    ),
                    "image_shape": [int(height), int(width), 3],
                }

            self.logger.info(
                "Completed melasma-like visual indicator analysis",
                extra={
                    "request_id": request_id,
                    "likelihood": likelihood,
                    "severity": severity.value,
                    "confidence": confidence,
                    "processing_time_ms": response["processing_time_ms"],
                },
            )

            return self._json_safe(response)

        except Exception as exc:
            self.logger.exception(
                "Melasma-like visual indicator analysis failed",
                extra={"request_id": request_id},
            )

            if not self.config.fail_soft:
                raise

            return self._json_safe(
                {
                    "analysis_type": "melasma_like_visual_indicators",
                    "request_id": request_id,
                    "disclaimer": (
                        "This is not a medical diagnosis. Analysis failed before "
                        "melasma-like visual indicators could be estimated."
                    ),
                    "error": {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "melasma_likelihood_0_100": 0.0,
                    "severity_level": MelasmaSeverity.UNLIKELY.value,
                    "affected_regions": [],
                    "symmetry_score": 0.0,
                    "bilateral_cheek_similarity": 0.0,
                    "confidence": 0.0,
                    "candidate_patch_count": 0,
                    "candidate_area_percentage": 0.0,
                    "patch_distribution": {},
                    "region_wise_melasma_likelihood": {},
                    "recommended_next_analysis": [
                        "retry_with_clear_front_facing_image",
                        "run_image_quality_analysis",
                        "run_skin_segmentation",
                    ],
                    "explanation": (
                        "Analysis could not be completed due to an input or processing error."
                    ),
                    "processing_time_ms": round(
                        float((time.perf_counter() - started) * 1000.0),
                        2,
                    ),
                }
            )

    def detect_candidate_patches(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray] = None,
        facial_region_masks: Optional[Mapping[str, np.ndarray]] = None,
        pigmentation_mask: Optional[np.ndarray] = None,
        fitzpatrick_skin_type: Optional[int] = None,
    ) -> CandidatePatchResult:
        """
        Detect melasma-like candidate patches.

        Returns:
            CandidatePatchResult containing mask, patches, baseline LAB, and area percentage.
        """
        image = self._validate_image(image)
        height, width = image.shape[:2]

        fitzpatrick_skin_type = self._validate_fitzpatrick(fitzpatrick_skin_type)

        skin_mask_u8 = self._prepare_mask(
            mask=skin_mask,
            image_shape=(height, width),
            fallback_full=True,
            name="skin_mask",
        )

        region_masks = self._prepare_region_masks(
            image_shape=(height, width),
            skin_mask=skin_mask_u8,
            facial_region_masks=facial_region_masks,
        )

        pigmentation_mask_u8 = self._prepare_mask(
            mask=pigmentation_mask,
            image_shape=(height, width),
            fallback_full=False,
            name="pigmentation_mask",
        )

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)

        l_channel = lab[:, :, 0]
        a_channel = lab[:, :, 1]
        b_channel = lab[:, :, 2]

        skin_pixels = skin_mask_u8 > 0
        skin_area = int(np.count_nonzero(skin_pixels))

        if skin_area < max(200, int(height * width * 0.02)):
            raise ValueError("Skin mask area is too small for reliable analysis.")

        baseline_lab = (
            float(np.median(l_channel[skin_pixels])),
            float(np.median(a_channel[skin_pixels])),
            float(np.median(b_channel[skin_pixels])),
        )

        baseline_l, baseline_a, baseline_b = baseline_lab

        l_darkening = np.clip(baseline_l - l_channel, 0, 255)
        b_brown_shift = np.clip(b_channel - baseline_b, 0, 255)
        a_warm_shift = np.clip(a_channel - baseline_a, 0, 255)

        adjusted_l_threshold = self._fitzpatrick_adjusted_l_threshold(
            fitzpatrick_skin_type
        )

        color_candidate = (
            (l_darkening >= adjusted_l_threshold)
            & (b_brown_shift >= self.config.lab_b_brown_shift_threshold)
            & (a_warm_shift >= self.config.lab_a_warm_shift_threshold)
            & skin_pixels
        )

        color_mask = np.zeros((height, width), dtype=np.uint8)
        color_mask[color_candidate] = 255

        adaptive_mask = self._adaptive_darkening_mask(
            l_darkening=l_darkening,
            skin_mask=skin_mask_u8,
        )

        candidate_mask = cv2.bitwise_and(color_mask, adaptive_mask)
        candidate_mask = cv2.bitwise_and(candidate_mask, skin_mask_u8)

        if pigmentation_mask_u8 is not None:
            candidate_mask = cv2.bitwise_and(candidate_mask, pigmentation_mask_u8)

        false_positive_mask = self._build_false_positive_mask(
            lab=lab,
            hsv=hsv,
            skin_mask=skin_mask_u8,
            facial_region_masks=region_masks,
        )

        candidate_mask = cv2.bitwise_and(
            candidate_mask,
            cv2.bitwise_not(false_positive_mask),
        )

        candidate_mask = self._remove_lighting_gradient_artifacts(
            image=image,
            candidate_mask=candidate_mask,
            skin_mask=skin_mask_u8,
        )

        candidate_mask = self._postprocess_candidate_mask(candidate_mask)

        patches = self._extract_patch_features(
            image=image,
            candidate_mask=candidate_mask,
            facial_region_masks=region_masks,
            baseline_lab=baseline_lab,
        )

        refined_mask = self._rebuild_mask_from_patches(
            image_shape=(height, width),
            source_mask=candidate_mask,
            patches=patches,
        )

        target_area = self._target_region_area(region_masks)
        candidate_area = int(np.count_nonzero(refined_mask))
        candidate_area_percentage = float(candidate_area / max(target_area, 1) * 100.0)

        return CandidatePatchResult(
            candidate_mask=refined_mask,
            patches=patches,
            baseline_lab=baseline_lab,
            candidate_area_percentage=candidate_area_percentage,
        )

    def calculate_symmetry_score(
        self,
        candidate_mask: np.ndarray,
        facial_region_masks: Optional[Mapping[str, np.ndarray]] = None,
    ) -> float:
        """
        Calculate bilateral symmetry score for melasma-like candidate regions.

        Score range:
        0.0 = no symmetry
        1.0 = strong bilateral similarity
        """
        mask = self._validate_binary_mask(candidate_mask, "candidate_mask")
        height, width = mask.shape[:2]

        if facial_region_masks:
            left_cheek = facial_region_masks.get("left_cheek")
            right_cheek = facial_region_masks.get("right_cheek")

            if left_cheek is not None and right_cheek is not None:
                left_cheek = self._prepare_mask(
                    left_cheek,
                    image_shape=(height, width),
                    fallback_full=False,
                    name="left_cheek",
                )
                right_cheek = self._prepare_mask(
                    right_cheek,
                    image_shape=(height, width),
                    fallback_full=False,
                    name="right_cheek",
                )

                left_area_ratio = self._masked_area_ratio(mask, left_cheek)
                right_area_ratio = self._masked_area_ratio(mask, right_cheek)

                area_similarity = self._ratio_similarity(
                    left_area_ratio,
                    right_area_ratio,
                )

                left_shape = self._mask_bbox(cv2.bitwise_and(mask, left_cheek))
                right_shape = self._mask_bbox(cv2.bitwise_and(mask, right_cheek))

                shape_similarity = self._bbox_shape_similarity(left_shape, right_shape)

                return float(
                    np.clip(
                        0.75 * area_similarity + 0.25 * shape_similarity,
                        0.0,
                        1.0,
                    )
                )

        left = mask[:, : width // 2]
        right = mask[:, width - width // 2 :]
        right_flipped = cv2.flip(right, 1)

        min_width = min(left.shape[1], right_flipped.shape[1])
        left = left[:, :min_width]
        right_flipped = right_flipped[:, :min_width]

        left_area = float(np.count_nonzero(left))
        right_area = float(np.count_nonzero(right_flipped))

        if left_area == 0 and right_area == 0:
            return 0.0

        area_similarity = self._ratio_similarity(left_area, right_area)

        intersection = float(np.logical_and(left > 0, right_flipped > 0).sum())
        union = float(np.logical_or(left > 0, right_flipped > 0).sum())
        mirrored_iou = intersection / union if union > 0 else 0.0

        return float(np.clip(0.65 * area_similarity + 0.35 * mirrored_iou, 0.0, 1.0))

    def score_melasma_likelihood(
        self,
        candidate_mask: np.ndarray,
        patches: List[PatchFeature],
        facial_region_masks: Mapping[str, np.ndarray],
        patch_distribution: Mapping[str, Any],
        region_likelihood: Mapping[str, Any],
        symmetry_score: float,
        bilateral_cheek_similarity: float,
        quality_metrics: Mapping[str, Any],
    ) -> Tuple[float, float, MelasmaSeverity]:
        """
        Generate final melasma-like visual indicator likelihood.

        Returns:
            likelihood_0_100, confidence_0_1, severity
        """
        if not patches:
            confidence = 0.45 * self._quality_modifier(quality_metrics)
            return 0.0, float(np.clip(confidence, 0.0, 1.0)), MelasmaSeverity.UNLIKELY

        target_area = self._target_region_area(facial_region_masks)
        candidate_area = float(np.count_nonzero(candidate_mask))
        affected_area_fraction = candidate_area / max(float(target_area), 1.0)

        affected_area_score = float(np.clip(math.sqrt(affected_area_fraction * 14.0), 0.0, 1.0))

        target_region_scores = [
            float(region_likelihood.get(region, {}).get("likelihood_0_100", 0.0))
            for region in MELASMA_TARGET_REGIONS
        ]

        region_distribution_score = float(np.mean(target_region_scores) / 100.0)

        color_consistency_score = self._patch_color_consistency(patches)
        mean_patch_confidence = float(np.mean([p.confidence for p in patches]))

        weighted_score = (
            self.config.affected_area_weight * affected_area_score
            + self.config.symmetry_weight * symmetry_score
            + self.config.bilateral_cheek_weight * bilateral_cheek_similarity
            + self.config.region_distribution_weight * region_distribution_score
            + self.config.color_consistency_weight * color_consistency_score
        )

        weighted_score = 0.82 * weighted_score + 0.18 * mean_patch_confidence

        quality_modifier = self._quality_modifier(quality_metrics)

        if quality_modifier < 0.55:
            weighted_score *= 0.82

        likelihood = float(np.clip(weighted_score * 100.0, 0.0, 100.0))

        confidence = float(
            np.clip(
                0.25
                + 0.25 * mean_patch_confidence
                + 0.20 * quality_modifier
                + 0.15 * symmetry_score
                + 0.15 * color_consistency_score,
                0.0,
                1.0,
            )
        )

        severity = self._severity_from_likelihood(likelihood)

        return likelihood, confidence, severity

    def generate_overlay(
        self,
        image: np.ndarray,
        melasma_candidate_mask: np.ndarray,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate BGR overlay image showing candidate melasma-like regions.

        This method returns an image array. It is not JSON-safe unless encoded.
        """
        image = self._validate_image(image)
        mask = self._validate_binary_mask(melasma_candidate_mask, "melasma_candidate_mask")

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError("image and melasma_candidate_mask dimensions do not match.")

        alpha_value = self.config.overlay_alpha if alpha is None else float(alpha)
        alpha_value = float(np.clip(alpha_value, 0.0, 1.0))

        overlay = image.copy()

        color_layer = np.zeros_like(image)
        color_layer[:, :, 1] = 160
        color_layer[:, :, 2] = 230

        mask_bool = mask > 0
        overlay[mask_bool] = cv2.addWeighted(
            image[mask_bool],
            1.0 - alpha_value,
            color_layer[mask_bool],
            alpha_value,
            0,
        )

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 190, 255), 2)

        return overlay

    # =========================================================================
    # Candidate Detection Helpers
    # =========================================================================

    def _adaptive_darkening_mask(
        self,
        l_darkening: np.ndarray,
        skin_mask: np.ndarray,
    ) -> np.ndarray:
        normalized = cv2.normalize(
            l_darkening.astype(np.float32),
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

        block_size = self._odd(max(7, self.config.adaptive_threshold_block_size))

        adaptive = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            self.config.adaptive_threshold_c,
        )

        return cv2.bitwise_and(adaptive, skin_mask)

    def _build_false_positive_mask(
        self,
        lab: np.ndarray,
        hsv: np.ndarray,
        skin_mask: np.ndarray,
        facial_region_masks: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        height, width = skin_mask.shape[:2]

        false_positive = np.zeros((height, width), dtype=np.uint8)

        l_channel = lab[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        hair_like = (
            (l_channel < self.config.very_dark_l_threshold)
            & (v_channel < self.config.dark_region_v_threshold)
            & (s_channel > self.config.hair_like_s_threshold)
            & (skin_mask > 0)
        )

        false_positive[hair_like] = 255

        for region_name in FALSE_POSITIVE_REGION_NAMES:
            region_mask = facial_region_masks.get(region_name)
            if region_mask is not None:
                false_positive = cv2.bitwise_or(false_positive, region_mask)

        upper_lip_mask = facial_region_masks.get("upper_lip")
        moustache_mask = facial_region_masks.get("moustache") or facial_region_masks.get("mustache")

        if moustache_mask is not None:
            false_positive = cv2.bitwise_or(false_positive, moustache_mask)

        if upper_lip_mask is not None:
            upper_pixels = upper_lip_mask > 0
            if np.count_nonzero(upper_pixels) > 0:
                upper_mean_l = float(np.mean(l_channel[upper_pixels]))
                upper_mean_v = float(np.mean(v_channel[upper_pixels]))

                if (
                    upper_mean_l < self.config.upper_lip_shadow_l_threshold
                    and upper_mean_v < 115
                ):
                    # Do not fully remove upper lip; suppress strongest shadow-like pixels only.
                    upper_shadow = np.zeros_like(false_positive)
                    upper_shadow[
                        upper_pixels
                        & (l_channel < self.config.upper_lip_shadow_l_threshold)
                    ] = 255
                    false_positive = cv2.bitwise_or(false_positive, upper_shadow)

        false_positive = cv2.bitwise_and(false_positive, skin_mask)
        false_positive = cv2.morphologyEx(
            false_positive,
            cv2.MORPH_DILATE,
            np.ones((5, 5), dtype=np.uint8),
            iterations=1,
        )

        return false_positive

    def _remove_lighting_gradient_artifacts(
        self,
        image: np.ndarray,
        candidate_mask: np.ndarray,
        skin_mask: np.ndarray,
    ) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_channel = lab[:, :, 0]

        blurred = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=29, sigmaY=29)

        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(grad_x, grad_y)

        skin_gradient_values = gradient[skin_mask > 0]

        if skin_gradient_values.size == 0:
            return candidate_mask

        threshold = max(
            self.config.shadow_gradient_min_threshold,
            float(np.percentile(
                skin_gradient_values,
                self.config.shadow_gradient_percentile,
            )),
        )

        shadow_like = np.zeros_like(candidate_mask)
        shadow_like[gradient > threshold] = 255

        shadow_like = cv2.morphologyEx(
            shadow_like,
            cv2.MORPH_DILATE,
            np.ones((7, 7), dtype=np.uint8),
            iterations=1,
        )

        return cv2.bitwise_and(candidate_mask, cv2.bitwise_not(shadow_like))

    def _postprocess_candidate_mask(self, mask: np.ndarray) -> np.ndarray:
        open_kernel = np.ones(
            (self.config.open_kernel_size, self.config.open_kernel_size),
            dtype=np.uint8,
        )
        close_kernel = np.ones(
            (self.config.close_kernel_size, self.config.close_kernel_size),
            dtype=np.uint8,
        )

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            close_kernel,
            iterations=self.config.close_iterations,
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

        cleaned = np.zeros_like(mask)

        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area >= self.config.min_patch_area_px:
                cleaned[labels == label_id] = 255

        return cleaned

    def _extract_patch_features(
        self,
        image: np.ndarray,
        candidate_mask: np.ndarray,
        facial_region_masks: Mapping[str, np.ndarray],
        baseline_lab: Tuple[float, float, float],
    ) -> List[PatchFeature]:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)

        height, width = candidate_mask.shape[:2]
        max_patch_area = int(height * width * self.config.max_patch_area_fraction)

        contours, _ = cv2.findContours(
            candidate_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        patches: List[PatchFeature] = []
        baseline_l, baseline_a, baseline_b = baseline_lab

        patch_id = 1

        for contour in contours:
            area = int(cv2.contourArea(contour))

            if area < self.config.min_patch_area_px:
                continue

            if area > max_patch_area:
                continue

            x, y, box_w, box_h = cv2.boundingRect(contour)

            if box_w <= 0 or box_h <= 0:
                continue

            bbox = (int(x), int(y), int(x + box_w), int(y + box_h))

            perimeter = float(cv2.arcLength(contour, True))
            circularity = (
                float(4.0 * math.pi * area / (perimeter * perimeter))
                if perimeter > 0
                else 0.0
            )

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(area / hull_area) if hull_area > 0 else 0.0
            extent = float(area / max(float(box_w * box_h), 1.0))
            aspect_ratio = float(box_w / max(float(box_h), 1.0))

            if solidity < self.config.min_patch_solidity:
                continue

            if extent < self.config.min_patch_extent:
                continue

            # Reduce freckles / tiny PIH / small circular spots.
            if (
                area <= self.config.small_round_patch_area_px
                and circularity >= self.config.max_small_patch_circularity
            ):
                continue

            patch_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(patch_mask, [contour], -1, 255, thickness=-1)

            pixels = patch_mask > 0

            if np.count_nonzero(pixels) <= 0:
                continue

            mean_lab = tuple(float(v) for v in np.mean(lab[pixels], axis=0))
            mean_hsv = tuple(float(v) for v in np.mean(hsv[pixels], axis=0))

            relative_l_darkening = float(max(0.0, baseline_l - mean_lab[0]))
            relative_a_warm_shift = float(max(0.0, mean_lab[1] - baseline_a))
            relative_b_brown_shift = float(max(0.0, mean_lab[2] - baseline_b))

            region = self._assign_region(patch_mask, facial_region_masks)

            region_priority = 1.0 if region in MELASMA_TARGET_REGIONS else 0.55

            color_score = float(
                np.clip(
                    0.45 * (relative_l_darkening / 28.0)
                    + 0.35 * (relative_b_brown_shift / 18.0)
                    + 0.20 * (relative_a_warm_shift / 14.0),
                    0.0,
                    1.0,
                )
            )

            shape_score = float(
                np.clip(
                    0.42 * solidity
                    + 0.28 * extent
                    + 0.15 * min(aspect_ratio, 1.0 / max(aspect_ratio, 1e-6))
                    + 0.15 * (1.0 - min(abs(circularity - 0.55), 1.0)),
                    0.0,
                    1.0,
                )
            )

            size_score = float(np.clip(area / 2200.0, 0.0, 1.0))

            confidence = float(
                np.clip(
                    0.46 * color_score
                    + 0.25 * shape_score
                    + 0.17 * size_score
                    + 0.12 * region_priority,
                    0.0,
                    1.0,
                )
            )

            patches.append(
                PatchFeature(
                    patch_id=patch_id,
                    area_px=area,
                    bbox_xyxy=bbox,
                    centroid_xy=self._contour_centroid(contour),
                    region=region,
                    mean_lab=mean_lab,
                    mean_hsv=mean_hsv,
                    relative_l_darkening=relative_l_darkening,
                    relative_b_brown_shift=relative_b_brown_shift,
                    relative_a_warm_shift=relative_a_warm_shift,
                    solidity=solidity,
                    circularity=circularity,
                    extent=extent,
                    aspect_ratio=aspect_ratio,
                    confidence=confidence,
                )
            )

            patch_id += 1

        patches.sort(key=lambda p: p.area_px * p.confidence, reverse=True)

        return patches

    def _rebuild_mask_from_patches(
        self,
        image_shape: Tuple[int, int],
        source_mask: np.ndarray,
        patches: List[PatchFeature],
    ) -> np.ndarray:
        height, width = image_shape
        refined = np.zeros((height, width), dtype=np.uint8)

        for patch in patches:
            x1, y1, x2, y2 = patch.bbox_xyxy
            roi = source_mask[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            contours, _ = cv2.findContours(
                roi,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for contour in contours:
                shifted = contour + np.array([[[x1, y1]]], dtype=np.int32)
                cv2.drawContours(refined, [shifted], -1, 255, thickness=-1)

        return refined

    # =========================================================================
    # Region / Distribution / Scoring Helpers
    # =========================================================================

    def _calculate_bilateral_cheek_similarity(
        self,
        candidate_mask: np.ndarray,
        facial_region_masks: Mapping[str, np.ndarray],
    ) -> float:
        left = facial_region_masks.get("left_cheek")
        right = facial_region_masks.get("right_cheek")

        if left is None or right is None:
            return self.calculate_symmetry_score(candidate_mask)

        left_ratio = self._masked_area_ratio(candidate_mask, left)
        right_ratio = self._masked_area_ratio(candidate_mask, right)

        return self._ratio_similarity(left_ratio, right_ratio)

    def _calculate_patch_distribution(
        self,
        candidate_mask: np.ndarray,
        patches: List[PatchFeature],
        facial_region_masks: Mapping[str, np.ndarray],
    ) -> Dict[str, Any]:
        total_candidate_area = max(float(np.count_nonzero(candidate_mask)), 1.0)

        distribution: Dict[str, Any] = {}

        for region in GENERAL_FACE_REGIONS:
            region_mask = facial_region_masks.get(region)

            if region_mask is None:
                continue

            region_area = float(np.count_nonzero(region_mask))

            if region_area <= 0:
                distribution[region] = {
                    "candidate_area_px": 0,
                    "candidate_area_percentage_of_region": 0.0,
                    "candidate_area_percentage_of_total_candidates": 0.0,
                    "patch_count": 0,
                }
                continue

            region_candidate_area = float(
                np.count_nonzero(cv2.bitwise_and(candidate_mask, region_mask))
            )

            patch_count = sum(1 for patch in patches if patch.region == region)

            distribution[region] = {
                "candidate_area_px": int(region_candidate_area),
                "candidate_area_percentage_of_region": round(
                    float(region_candidate_area / region_area * 100.0),
                    4,
                ),
                "candidate_area_percentage_of_total_candidates": round(
                    float(region_candidate_area / total_candidate_area * 100.0),
                    4,
                ),
                "patch_count": int(patch_count),
            }

        return distribution

    def _calculate_region_likelihood(
        self,
        candidate_mask: np.ndarray,
        patches: List[PatchFeature],
        facial_region_masks: Mapping[str, np.ndarray],
        symmetry_score: float,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}

        for region in GENERAL_FACE_REGIONS:
            region_mask = facial_region_masks.get(region)

            if region_mask is None:
                continue

            region_area = float(np.count_nonzero(region_mask))

            if region_area <= 0:
                result[region] = {
                    "likelihood_0_100": 0.0,
                    "area_percentage": 0.0,
                    "patch_count": 0,
                    "mean_patch_confidence": 0.0,
                }
                continue

            region_candidate_mask = cv2.bitwise_and(candidate_mask, region_mask)
            region_candidate_area = float(np.count_nonzero(region_candidate_mask))
            area_percentage = float(region_candidate_area / region_area * 100.0)

            region_patches = [patch for patch in patches if patch.region == region]
            mean_patch_confidence = (
                float(np.mean([patch.confidence for patch in region_patches]))
                if region_patches
                else 0.0
            )

            region_priority = 1.0 if region in MELASMA_TARGET_REGIONS else 0.50

            likelihood = (
                46.0 * np.clip(area_percentage / 8.5, 0.0, 1.0)
                + 34.0 * mean_patch_confidence
                + 20.0 * symmetry_score
            ) * region_priority

            result[region] = {
                "likelihood_0_100": round(float(np.clip(likelihood, 0.0, 100.0)), 2),
                "area_percentage": round(float(area_percentage), 4),
                "patch_count": int(len(region_patches)),
                "mean_patch_confidence": round(float(mean_patch_confidence), 4),
            }

        return result

    def _target_region_area(self, facial_region_masks: Mapping[str, np.ndarray]) -> int:
        combined: Optional[np.ndarray] = None

        for region in MELASMA_TARGET_REGIONS:
            mask = facial_region_masks.get(region)

            if mask is None:
                continue

            if combined is None:
                combined = mask.copy()
            else:
                combined = cv2.bitwise_or(combined, mask)

        if combined is None:
            return 1

        return int(np.count_nonzero(combined))

    def _patch_color_consistency(self, patches: List[PatchFeature]) -> float:
        if not patches:
            return 0.0

        if len(patches) == 1:
            return 0.68

        lab_values = np.array([patch.mean_lab for patch in patches], dtype=np.float32)

        std_l = float(np.std(lab_values[:, 0]))
        std_a = float(np.std(lab_values[:, 1]))
        std_b = float(np.std(lab_values[:, 2]))

        inconsistency = (std_l / 45.0 + std_a / 24.0 + std_b / 24.0) / 3.0
        consistency = 1.0 - float(np.clip(inconsistency, 0.0, 1.0))

        return float(np.clip(consistency, 0.0, 1.0))

    def _severity_from_likelihood(self, likelihood: float) -> MelasmaSeverity:
        if likelihood < 20.0:
            return MelasmaSeverity.UNLIKELY
        if likelihood < 42.0:
            return MelasmaSeverity.LOW
        if likelihood < 70.0:
            return MelasmaSeverity.MODERATE
        return MelasmaSeverity.HIGH

    # =========================================================================
    # Explanation / Recommendations
    # =========================================================================

    def _build_explanation(
        self,
        likelihood: float,
        severity: MelasmaSeverity,
        confidence: float,
        symmetry_score: float,
        bilateral_cheek_similarity: float,
        patches: List[PatchFeature],
        affected_regions: List[str],
        quality_metrics: Mapping[str, Any],
    ) -> str:
        if severity == MelasmaSeverity.UNLIKELY:
            return (
                "The image shows limited AI-estimated melasma-like visual indicators. "
                "Detected pigmentation does not strongly match broad, symmetric "
                "brown or gray-brown patch patterns in common melasma-prone regions. "
                "This is not a diagnosis."
            )

        regions_text = ", ".join(affected_regions) if affected_regions else "limited facial regions"

        return (
            f"The image shows {severity.value} AI-estimated melasma-like visual "
            f"indicators with a likelihood score of {likelihood:.1f}/100. "
            f"Candidate pigmentation was mainly observed around {regions_text}. "
            f"The score considered brown/gray-brown color deviation, patch morphology, "
            f"region distribution, facial symmetry, and bilateral cheek similarity. "
            f"Symmetry score was {symmetry_score:.2f}, bilateral cheek similarity was "
            f"{bilateral_cheek_similarity:.2f}, and {len(patches)} candidate patch group(s) "
            f"were detected. Confidence is {confidence:.2f}. Image quality modifier was "
            f"{float(quality_metrics.get('quality_modifier', 0.0)):.2f}. "
            "This is not a medical diagnosis."
        )

    def _build_recommended_next_analysis(
        self,
        severity: MelasmaSeverity,
        confidence: float,
        affected_regions: List[str],
        quality_metrics: Mapping[str, Any],
    ) -> List[str]:
        recommendations: List[str] = [
            "run_general_pigmentation_analysis",
            "run_pih_detector",
            "run_uv_damage_analysis",
        ]

        if confidence < 0.55:
            recommendations.insert(0, "run_image_quality_analysis")

        if float(quality_metrics.get("quality_modifier", 1.0)) < 0.65:
            recommendations.insert(0, "repeat_capture_with_even_lighting")

        if "upper_lip" in affected_regions:
            recommendations.append("review_upper_lip_shadow_or_moustache_false_positive")

        if severity in {MelasmaSeverity.MODERATE, MelasmaSeverity.HIGH}:
            recommendations.append("recommend_dermatologist_review_for_clinical_confirmation")

        return list(dict.fromkeys(recommendations))

    # =========================================================================
    # Image Quality
    # =========================================================================

    def _estimate_image_quality(
        self,
        image: np.ndarray,
        skin_mask: np.ndarray,
        lighting_metadata: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        skin_pixels = skin_mask > 0

        if np.count_nonzero(skin_pixels) == 0:
            return {
                "quality_modifier": 0.25,
                "blur_score": 0.0,
                "lighting_uniformity": 0.0,
                "notes": ["empty_skin_mask"],
            }

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        blur_modifier = float(
            np.clip(blur_score / self.config.blur_reference_variance, 0.15, 1.0)
        )

        l_channel = lab[:, :, 0].astype(np.float32)
        skin_l = l_channel[skin_pixels]

        lighting_std = float(np.std(skin_l))
        lighting_uniformity = float(
            np.clip(1.0 - lighting_std / self.config.lighting_std_reference, 0.0, 1.0)
        )

        external_modifier = 1.0
        notes: List[str] = []

        if lighting_metadata:
            if lighting_metadata.get("low_light") is True:
                external_modifier *= 0.82
                notes.append("low_light_metadata")
            if lighting_metadata.get("overexposed") is True:
                external_modifier *= 0.82
                notes.append("overexposed_metadata")
            if lighting_metadata.get("uneven_lighting") is True:
                external_modifier *= 0.76
                notes.append("uneven_lighting_metadata")
            if lighting_metadata.get("beauty_filter_detected") is True:
                external_modifier *= 0.70
                notes.append("beauty_filter_possible")

        if blur_score < 45:
            notes.append("possible_blur")

        if lighting_uniformity < 0.55:
            notes.append("uneven_lighting_possible")

        quality_modifier = float(
            np.clip(
                0.42 * blur_modifier
                + 0.43 * lighting_uniformity
                + 0.15 * external_modifier,
                0.0,
                1.0,
            )
        )

        return {
            "quality_modifier": round(quality_modifier, 4),
            "blur_score": round(blur_score, 4),
            "lighting_uniformity": round(lighting_uniformity, 4),
            "lighting_std": round(lighting_std, 4),
            "notes": notes,
        }

    def _quality_modifier(self, quality_metrics: Mapping[str, Any]) -> float:
        return float(np.clip(float(quality_metrics.get("quality_modifier", 0.75)), 0.0, 1.0))

    # =========================================================================
    # Mask / Region Helpers
    # =========================================================================

    def _prepare_region_masks(
        self,
        image_shape: Tuple[int, int],
        skin_mask: np.ndarray,
        facial_region_masks: Optional[Mapping[str, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        height, width = image_shape

        prepared: Dict[str, np.ndarray] = {}

        if facial_region_masks:
            for name, mask in facial_region_masks.items():
                if mask is None:
                    continue

                prepared[str(name)] = self._prepare_mask(
                    mask=mask,
                    image_shape=(height, width),
                    fallback_full=False,
                    name=str(name),
                )

        for region in GENERAL_FACE_REGIONS:
            if region not in prepared:
                prepared[region] = self._fallback_region_mask(
                    region=region,
                    image_shape=(height, width),
                    skin_mask=skin_mask,
                )

        return prepared

    def _fallback_region_mask(
        self,
        region: str,
        image_shape: Tuple[int, int],
        skin_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Fallback approximate masks.

        Production recommendation:
        Use face landmarks / face parsing masks instead of these fallback rectangles.
        """
        height, width = image_shape
        mask = np.zeros((height, width), dtype=np.uint8)

        boxes = {
            "forehead": (0.22, 0.07, 0.78, 0.30),
            "left_cheek": (0.10, 0.34, 0.43, 0.68),
            "right_cheek": (0.57, 0.34, 0.90, 0.68),
            "upper_lip": (0.34, 0.61, 0.66, 0.75),
            "nose_bridge": (0.43, 0.25, 0.57, 0.57),
            "chin": (0.34, 0.75, 0.66, 0.93),
            "jawline": (0.14, 0.67, 0.86, 0.94),
        }

        if region not in boxes:
            return mask

        x1f, y1f, x2f, y2f = boxes[region]

        x1 = int(x1f * width)
        y1 = int(y1f * height)
        x2 = int(x2f * width)
        y2 = int(y2f * height)

        mask[y1:y2, x1:x2] = 255

        return cv2.bitwise_and(mask, skin_mask)

    def _assign_region(
        self,
        patch_mask: np.ndarray,
        facial_region_masks: Mapping[str, np.ndarray],
    ) -> str:
        best_region = "unknown"
        best_overlap = 0

        for region, region_mask in facial_region_masks.items():
            overlap = int(np.count_nonzero(cv2.bitwise_and(patch_mask, region_mask)))

            if overlap > best_overlap:
                best_overlap = overlap
                best_region = region

        return best_region

    # =========================================================================
    # Validation
    # =========================================================================

    def _validate_image(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("image cannot be None.")

        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be an OpenCV BGR image with shape HxWx3.")

        height, width = image.shape[:2]

        if min(height, width) < self.config.min_image_size_px:
            raise ValueError(
                f"image is too small. Minimum dimension is "
                f"{self.config.min_image_size_px}px."
            )

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        return image

    def _validate_binary_mask(self, mask: np.ndarray, name: str) -> np.ndarray:
        if mask is None:
            raise ValueError(f"{name} cannot be None.")

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array.")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        mask_u8 = np.clip(mask, 0, 255).astype(np.uint8)
        _, mask_u8 = cv2.threshold(mask_u8, 0, 255, cv2.THRESH_BINARY)

        return mask_u8

    def _prepare_mask(
        self,
        mask: Optional[np.ndarray],
        image_shape: Tuple[int, int],
        fallback_full: bool,
        name: str,
    ) -> Optional[np.ndarray]:
        height, width = image_shape

        if mask is None:
            if fallback_full:
                return np.full((height, width), 255, dtype=np.uint8)
            return None

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array.")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        mask_u8 = np.clip(mask, 0, 255).astype(np.uint8)
        _, mask_u8 = cv2.threshold(mask_u8, 0, 255, cv2.THRESH_BINARY)

        return mask_u8

    def _validate_fitzpatrick(self, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None

        try:
            value_int = int(value)
        except Exception as exc:
            raise ValueError("fitzpatrick_skin_type must be an integer from 1 to 6.") from exc

        if value_int < 1 or value_int > 6:
            raise ValueError("fitzpatrick_skin_type must be between 1 and 6.")

        return value_int

    # =========================================================================
    # Math / Geometry Helpers
    # =========================================================================

    def _fitzpatrick_adjusted_l_threshold(
        self,
        fitzpatrick_skin_type: Optional[int],
    ) -> float:
        base = self.config.lab_l_darkening_threshold

        if fitzpatrick_skin_type is None:
            return base

        if fitzpatrick_skin_type <= 2:
            return base + 1.5

        if fitzpatrick_skin_type in (3, 4):
            return base

        return max(4.5, base - 2.0)

    def _masked_area_ratio(self, mask: np.ndarray, region_mask: np.ndarray) -> float:
        region_area = float(np.count_nonzero(region_mask))

        if region_area <= 0:
            return 0.0

        overlap = float(np.count_nonzero(cv2.bitwise_and(mask, region_mask)))
        return float(overlap / region_area)

    def _ratio_similarity(self, a: float, b: float) -> float:
        a = float(a)
        b = float(b)

        if a <= 0 and b <= 0:
            return 0.0

        return float(min(a, b) / max(a, b, 1e-6))

    def _mask_bbox(self, mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        ys, xs = np.where(mask > 0)

        if len(xs) == 0 or len(ys) == 0:
            return None

        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    def _bbox_shape_similarity(
        self,
        bbox_a: Optional[Tuple[int, int, int, int]],
        bbox_b: Optional[Tuple[int, int, int, int]],
    ) -> float:
        if bbox_a is None or bbox_b is None:
            return 0.0

        ax1, ay1, ax2, ay2 = bbox_a
        bx1, by1, bx2, by2 = bbox_b

        aw = max(float(ax2 - ax1), 1.0)
        ah = max(float(ay2 - ay1), 1.0)
        bw = max(float(bx2 - bx1), 1.0)
        bh = max(float(by2 - by1), 1.0)

        width_similarity = self._ratio_similarity(aw, bw)
        height_similarity = self._ratio_similarity(ah, bh)
        area_similarity = self._ratio_similarity(aw * ah, bw * bh)

        return float(
            np.clip(
                (width_similarity + height_similarity + area_similarity) / 3.0,
                0.0,
                1.0,
            )
        )

    def _contour_centroid(self, contour: np.ndarray) -> Tuple[float, float]:
        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            x, y, width, height = cv2.boundingRect(contour)
            return float(x + width / 2.0), float(y + height / 2.0)

        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])

        return cx, cy

    def _odd(self, value: int) -> int:
        value = int(value)
        return value if value % 2 == 1 else value + 1

    # =========================================================================
    # Visual Output / JSON
    # =========================================================================

    def _build_visual_outputs(
        self,
        image: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> Dict[str, Any]:
        overlay = self.generate_overlay(image, candidate_mask)

        if self.config.encode_visual_outputs_base64:
            return {
                "melasma_candidate_mask_png_base64": self._encode_png_base64(candidate_mask),
                "overlay_png_base64": self._encode_png_base64(overlay),
            }

        return {
            "melasma_candidate_mask_shape": [int(v) for v in candidate_mask.shape],
            "overlay_shape": [int(v) for v in overlay.shape],
            "note": (
                "Visual outputs were generated but not encoded because "
                "encode_visual_outputs_base64=False."
            ),
        }

    def _encode_png_base64(self, image: np.ndarray) -> str:
        success, buffer = cv2.imencode(".png", image)

        if not success:
            raise RuntimeError("Failed to encode PNG visual output.")

        return base64.b64encode(buffer.tobytes()).decode("utf-8")

    def _json_safe(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): self._json_safe(v) for k, v in value.items()}

        if isinstance(value, list):
            return [self._json_safe(v) for v in value]

        if isinstance(value, tuple):
            return [self._json_safe(v) for v in value]

        if isinstance(value, Enum):
            return value.value

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.integer):
            return int(value)

        if isinstance(value, np.floating):
            return float(value)

        if isinstance(value, np.bool_):
            return bool(value)

        return value


# =============================================================================
# Example local usage
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    image_path = "face.jpg"
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    detector = MelasmaDetector(
        MelasmaDetectorConfig(
            include_visual_outputs=True,
            include_patch_details=True,
            enable_debug_metrics=True,
        )
    )

    report = detector.analyze(
        image=img,
        fitzpatrick_skin_type=4,
        request_id="local-test",
    )

    print(report)
