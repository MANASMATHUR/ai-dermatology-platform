"""
uv_damage_analysis.py
=====================

Production-grade UV-damage-like visual indicator analyzer for an AI dermatology platform.

Responsibility:
Estimate UV-damage-like visual indicators and sun-exposure-related pigmentation/texture patterns
from non-clinical face/skin images.

Important:
- This module does NOT diagnose UV damage, photodamage, melasma, skin cancer, or any medical condition.
- Outputs are AI-estimated visual indicators only.
- Designed for FastAPI-compatible JSON-safe responses.
- Classical computer vision first, with hooks for future deep learning, weather/UV API,
  and longitudinal user tracking.

Core outputs:
- uv_damage_score_0_100
- severity_level: low | mild | moderate | high
- affected_regions
- region-wise UV indicator scores
- sun exposure pattern map
- optional base64 heatmap/overlay
- image quality flags
- previous-scan comparison
- preventive recommendations

Author: AI Dermatology Platform
"""

from __future__ import annotations

import base64
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# -----------------------------------------------------------------------------
# Type aliases
# -----------------------------------------------------------------------------

ImageArray = np.ndarray
MaskArray = np.ndarray
JSONDict = Dict[str, Any]


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------

class UVSeverityLevel(str, Enum):
    LOW = "low"
    MILD = "mild"
    MODERATE = "moderate"
    HIGH = "high"


class FitzpatrickSkinType(str, Enum):
    TYPE_1 = "I"
    TYPE_2 = "II"
    TYPE_3 = "III"
    TYPE_4 = "IV"
    TYPE_5 = "V"
    TYPE_6 = "VI"
    UNKNOWN = "unknown"


# -----------------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class UVDamageAnalyzerConfig:
    """
    Configuration for UV-damage-like visual indicator analysis.
    """

    min_image_size: int = 128
    resize_max_side: int = 1024

    # Mask cleanup
    skin_mask_erode_iterations: int = 1
    skin_mask_dilate_iterations: int = 1

    # Local pigmentation analysis
    local_window_size: int = 35
    dark_spot_min_area_ratio: float = 0.000015
    dark_spot_max_area_ratio: float = 0.025

    # Heatmap / overlay
    return_base64_maps_by_default: bool = False
    overlay_alpha: float = 0.42
    heatmap_jpeg_quality: int = 85

    # Region weighting for sun-exposed areas
    region_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "forehead": 1.15,
            "left_cheek": 1.2,
            "right_cheek": 1.2,
            "nose": 1.2,
            "nose_bridge": 1.3,
            "chin": 0.9,
            "jawline": 0.82,
            "under_eye": 1.0,
            "upper_lip": 0.9,
            "full_skin": 1.0,
            "unknown": 1.0,
        }
    )

    # Score weights
    pigmentation_weight: float = 0.42
    texture_weight: float = 0.23
    dullness_weight: float = 0.15
    uneven_tone_weight: float = 0.12
    lifestyle_weight: float = 0.08

    # Confidence behavior
    min_skin_coverage_for_good_confidence: float = 0.18
    uneven_lighting_penalty_strength: float = 0.22

    # False-positive control
    enable_shadow_suppression: bool = True
    enable_hair_like_suppression: bool = True
    enable_overexposure_penalty: bool = True
    enable_underexposure_penalty: bool = True

    # Future hooks
    enable_future_deep_model_hook: bool = True
    enable_future_uv_api_hook: bool = True
    enable_longitudinal_tracking_hook: bool = True


@dataclass
class RegionUVIndicators:
    region: str
    score_0_100: float
    pigmentation_score_0_100: float
    texture_score_0_100: float
    dullness_score_0_100: float
    uneven_tone_score_0_100: float
    affected_area_percent: float
    confidence: float
    contributing_factors: List[str]


# -----------------------------------------------------------------------------
# Main Analyzer
# -----------------------------------------------------------------------------

class UVDamageAnalyzer:
    """
    Estimate UV-damage-like visual indicators from face/skin images.

    This analyzer is production-ready for MVP/beta backend use as a classical CV module.
    For medical-grade usage, validate against dermatologist-reviewed datasets.
    """

    def __init__(self, config: Optional[UVDamageAnalyzerConfig] = None) -> None:
        self.config = config or UVDamageAnalyzerConfig()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def analyze(
        self,
        image: ImageArray,
        skin_mask: Optional[MaskArray] = None,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
        fitzpatrick_skin_type: Optional[Union[str, FitzpatrickSkinType]] = None,
        pigmentation_report: Optional[Mapping[str, Any]] = None,
        wrinkle_fine_line_report: Optional[Mapping[str, Any]] = None,
        lifestyle_metadata: Optional[Mapping[str, Any]] = None,
        previous_uv_reports: Optional[Sequence[Mapping[str, Any]]] = None,
        return_visual_maps: Optional[bool] = None,
        request_id: Optional[str] = None,
    ) -> JSONDict:
        """
        Analyze UV-damage-like visual indicators.

        Args:
            image:
                OpenCV BGR image or NumPy image.
            skin_mask:
                Optional binary skin mask. Non-zero means skin.
            facial_region_masks:
                Optional mapping of region name to binary mask.
            fitzpatrick_skin_type:
                Optional Fitzpatrick type: I, II, III, IV, V, VI, unknown.
            pigmentation_report:
                Optional output from pigmentation detector.
            wrinkle_fine_line_report:
                Optional output from wrinkle/fine-line modules.
            lifestyle_metadata:
                Optional metadata:
                {
                    "sunscreen_use": "daily" | "sometimes" | "rarely" | "never" | "unknown",
                    "outdoor_exposure": "low" | "moderate" | "high" | "unknown",
                    "location_uv_index": 0-15,
                    "occupation_outdoor": bool,
                    "recent_sun_exposure": "low" | "moderate" | "high",
                    "outdoor_exposure_minutes": int,
                    "sunscreen_reapplied": bool
                }
            previous_uv_reports:
                Optional previous UV reports for longitudinal comparison.
            return_visual_maps:
                If True, returns base64 heatmap and overlay for frontend.
            request_id:
                Optional request id for logs.

        Returns:
            JSON-safe UV visual indicator report.
        """

        start = time.perf_counter()

        try:
            image_bgr = self._validate_and_prepare_image(image)
            original_h, original_w = image_bgr.shape[:2]

            image_bgr, resize_scale = self._resize_if_needed(image_bgr)
            h, w = image_bgr.shape[:2]

            prepared_skin_mask = self._prepare_skin_mask(
                skin_mask=skin_mask,
                target_shape=(h, w),
            )

            prepared_region_masks = self._prepare_region_masks(
                facial_region_masks=facial_region_masks,
                target_shape=(h, w),
            )

            fitzpatrick = self._normalize_fitzpatrick_type(fitzpatrick_skin_type)

            lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

            lighting_quality = self._estimate_lighting_quality(
                lab=lab,
                hsv=hsv,
                skin_mask=prepared_skin_mask,
            )

            image_quality_flags = self.validate_input_quality(
                image_bgr=image_bgr,
                lab=lab,
                hsv=hsv,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
            )

            false_positive_masks = self._build_false_positive_masks(
                image_bgr=image_bgr,
                lab=lab,
                hsv=hsv,
                gray=gray,
                skin_mask=prepared_skin_mask,
            )

            combined_metrics = self.combine_pigmentation_and_texture(
                image_bgr=image_bgr,
                lab=lab,
                hsv=hsv,
                gray=gray,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                fitzpatrick_skin_type=fitzpatrick,
                pigmentation_report=pigmentation_report,
                wrinkle_fine_line_report=wrinkle_fine_line_report,
                false_positive_masks=false_positive_masks,
            )

            should_return_maps = (
                self.config.return_base64_maps_by_default
                if return_visual_maps is None
                else bool(return_visual_maps)
            )

            exposure_map = self.generate_exposure_map(
                image_bgr=image_bgr,
                combined_metrics=combined_metrics,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                return_visual_maps=should_return_maps,
            )

            uv_score = self.calculate_uv_score(
                combined_metrics=combined_metrics,
                lifestyle_metadata=lifestyle_metadata,
                lighting_quality=lighting_quality,
                image_quality_flags=image_quality_flags,
            )

            severity_level = self._score_to_severity(uv_score)

            affected_regions = self._extract_affected_regions(
                region_scores=combined_metrics["region_scores"],
                min_score=35.0,
            )

            contributing_factors = self._generate_contributing_factors(
                combined_metrics=combined_metrics,
                lifestyle_metadata=lifestyle_metadata,
                lighting_quality=lighting_quality,
                image_quality_flags=image_quality_flags,
            )

            notable_patterns = self._generate_notable_patterns(
                region_scores=combined_metrics["region_scores"],
                contributing_factors=contributing_factors,
            )

            confidence = self._calculate_confidence(
                skin_mask=prepared_skin_mask,
                lighting_quality=lighting_quality,
                image_quality_flags=image_quality_flags,
                region_scores=combined_metrics["region_scores"],
                pigmentation_report=pigmentation_report,
                wrinkle_fine_line_report=wrinkle_fine_line_report,
                lifestyle_metadata=lifestyle_metadata,
            )

            longitudinal_comparison = self.compare_with_previous_scan(
                current_score_0_100=uv_score,
                current_region_scores=combined_metrics["region_scores"],
                previous_uv_reports=previous_uv_reports,
            )

            recommendations = self.generate_recommendations(
                uv_score_0_100=uv_score,
                severity_level=severity_level,
                fitzpatrick_skin_type=fitzpatrick,
                lifestyle_metadata=lifestyle_metadata,
                contributing_factors=contributing_factors,
                image_quality_flags=image_quality_flags,
            )

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

            report: JSONDict = {
                "request_id": request_id,
                "module": "uv_damage_analysis",
                "label": "AI-estimated UV-damage-like visual indicators",
                "disclaimer": (
                    "This is not a medical diagnosis. This report estimates visible "
                    "sun-exposure-related pigmentation, dullness, uneven tone, and texture "
                    "indicators from the provided image."
                ),
                "image_info": {
                    "original_width": int(original_w),
                    "original_height": int(original_h),
                    "processed_width": int(w),
                    "processed_height": int(h),
                    "resize_scale": float(resize_scale),
                },
                "uv_damage_score_0_100": self._round_float(uv_score),
                "severity_level": severity_level.value,
                "affected_regions": affected_regions,
                "region_wise_uv_indicator_scores": [
                    self._region_dataclass_to_json(region)
                    for region in combined_metrics["region_scores"]
                ],
                "sun_exposure_pattern_map": exposure_map,
                "notable_patterns": notable_patterns,
                "contributing_factors": contributing_factors,
                "confidence": self._round_float(confidence),
                "lighting_quality": lighting_quality,
                "image_quality_flags": image_quality_flags,
                "fitzpatrick_skin_type": fitzpatrick.value,
                "longitudinal_comparison": longitudinal_comparison,
                "preventive_recommendations": recommendations,
                "explanation": self._generate_explanation(
                    uv_score=uv_score,
                    severity_level=severity_level,
                    affected_regions=affected_regions,
                    contributing_factors=contributing_factors,
                    confidence=confidence,
                    image_quality_flags=image_quality_flags,
                ),
                "frontend_payload": self.export_frontend_payload(
                    report_summary={
                        "uv_damage_score_0_100": uv_score,
                        "severity_level": severity_level.value,
                        "affected_regions": affected_regions,
                        "confidence": confidence,
                    },
                    exposure_map=exposure_map,
                ),
                "future_integration_hooks": {
                    "weather_uv_index_api_ready": self.config.enable_future_uv_api_hook,
                    "deep_model_ready": self.config.enable_future_deep_model_hook,
                    "longitudinal_tracking_ready": self.config.enable_longitudinal_tracking_hook,
                    "region_mask_auto_generation_ready": True,
                },
                "processing_ms": elapsed_ms,
                "status": "success",
            }

            logger.info(
                "UV visual indicator analysis completed",
                extra={
                    "request_id": request_id,
                    "uv_score": report["uv_damage_score_0_100"],
                    "severity": report["severity_level"],
                    "confidence": report["confidence"],
                    "processing_ms": elapsed_ms,
                },
            )

            return self._json_safe(report)

        except Exception as exc:
            logger.exception(
                "UV visual indicator analysis failed",
                extra={"request_id": request_id},
            )
            return self._json_safe(
                {
                    "request_id": request_id,
                    "module": "uv_damage_analysis",
                    "label": "AI-estimated UV-damage-like visual indicators",
                    "status": "error",
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc),
                    "uv_damage_score_0_100": None,
                    "severity_level": None,
                    "confidence": 0.0,
                    "disclaimer": (
                        "This is not a medical diagnosis. Analysis failed before "
                        "a reliable visual indicator estimate could be produced."
                    ),
                }
            )

    # -------------------------------------------------------------------------
    # Required public methods
    # -------------------------------------------------------------------------

    def calculate_uv_score(
        self,
        combined_metrics: Mapping[str, Any],
        lifestyle_metadata: Optional[Mapping[str, Any]] = None,
        lighting_quality: Optional[Mapping[str, Any]] = None,
        image_quality_flags: Optional[Mapping[str, Any]] = None,
    ) -> float:
        """
        Calculate final UV-damage-like visual indicator score from 0 to 100.
        """

        global_scores = combined_metrics.get("global_scores", {})

        pigmentation_score = float(global_scores.get("pigmentation_score_0_100", 0.0))
        texture_score = float(global_scores.get("texture_score_0_100", 0.0))
        dullness_score = float(global_scores.get("dullness_score_0_100", 0.0))
        uneven_tone_score = float(global_scores.get("uneven_tone_score_0_100", 0.0))

        lifestyle_score = self._lifestyle_uv_risk_score(lifestyle_metadata)

        cfg = self.config

        weighted_score = (
            pigmentation_score * cfg.pigmentation_weight
            + texture_score * cfg.texture_weight
            + dullness_score * cfg.dullness_weight
            + uneven_tone_score * cfg.uneven_tone_weight
            + lifestyle_score * cfg.lifestyle_weight
        )

        if lighting_quality:
            lighting_penalty = float(lighting_quality.get("score_penalty", 0.0))
            weighted_score *= max(0.72, 1.0 - lighting_penalty)

        if image_quality_flags:
            quality_penalty = float(image_quality_flags.get("score_penalty", 0.0))
            weighted_score *= max(0.70, 1.0 - quality_penalty)

        return self._clip_0_100(weighted_score)

    def generate_exposure_map(
        self,
        image_bgr: ImageArray,
        combined_metrics: Mapping[str, Any],
        skin_mask: MaskArray,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
        return_visual_maps: bool = False,
    ) -> JSONDict:
        """
        Generate sun-exposure pattern map summary.

        If return_visual_maps=True, returns base64 heatmap and overlay.
        """

        h, w = image_bgr.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)

        region_scores: Sequence[RegionUVIndicators] = combined_metrics.get("region_scores", [])

        if facial_region_masks:
            for region_result in region_scores:
                mask = facial_region_masks.get(region_result.region)
                if mask is None:
                    continue

                mask_bool = mask > 0
                region_weight = float(self.config.region_weights.get(region_result.region, 1.0))
                heatmap[mask_bool] = np.maximum(
                    heatmap[mask_bool],
                    float(region_result.score_0_100) * region_weight,
                )
        else:
            heatmap[skin_mask > 0] = float(
                combined_metrics.get("global_scores", {}).get("combined_score_0_100", 0.0)
            )

        heatmap = np.clip(heatmap, 0, 100)

        if np.any(skin_mask > 0):
            exposure_mean = float(np.mean(heatmap[skin_mask > 0]))
            exposure_max = float(np.max(heatmap[skin_mask > 0]))
        else:
            exposure_mean = 0.0
            exposure_max = 0.0

        hotspots = self._extract_hotspots_from_heatmap(
            heatmap=heatmap,
            skin_mask=skin_mask,
            facial_region_masks=facial_region_masks,
        )

        response: JSONDict = {
            "map_type": "region_weighted_uv_visual_indicator_map",
            "description": (
                "Compact JSON summary of sun-exposure-like visual patterns. "
                "Higher values indicate stronger visible pigmentation/texture indicators."
            ),
            "height": int(h),
            "width": int(w),
            "mean_intensity_0_100": self._round_float(exposure_mean),
            "max_intensity_0_100": self._round_float(exposure_max),
            "hotspots": hotspots,
            "full_heatmap_returned": False,
        }

        if return_visual_maps:
            encoded = self.encode_exposure_overlay(
                image_bgr=image_bgr,
                heatmap_0_100=heatmap,
                skin_mask=skin_mask,
            )
            response.update(encoded)
            response["full_heatmap_returned"] = True

        return self._json_safe(response)

    def combine_pigmentation_and_texture(
        self,
        image_bgr: ImageArray,
        lab: Optional[ImageArray] = None,
        hsv: Optional[ImageArray] = None,
        gray: Optional[ImageArray] = None,
        skin_mask: Optional[MaskArray] = None,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
        fitzpatrick_skin_type: Union[str, FitzpatrickSkinType, None] = None,
        pigmentation_report: Optional[Mapping[str, Any]] = None,
        wrinkle_fine_line_report: Optional[Mapping[str, Any]] = None,
        false_positive_masks: Optional[Mapping[str, MaskArray]] = None,
    ) -> JSONDict:
        """
        Combine visual pigmentation and texture indicators.

        Uses:
        - LAB color deviation
        - HSV saturation/value distribution
        - adaptive local tone deviation
        - texture roughness
        - optional pigmentation and wrinkle/fine-line reports
        - false-positive suppression masks
        """

        if lab is None:
            lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        if hsv is None:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        if gray is None:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        h, w = image_bgr.shape[:2]

        if skin_mask is None:
            skin_mask = np.ones((h, w), dtype=np.uint8) * 255

        fitzpatrick = self._normalize_fitzpatrick_type(fitzpatrick_skin_type)

        valid_skin_mask = skin_mask.copy()

        if false_positive_masks:
            for mask_name, suppress_mask in false_positive_masks.items():
                if suppress_mask is None:
                    continue
                suppress_mask = self._ensure_binary_mask(suppress_mask)
                if suppress_mask.shape[:2] != valid_skin_mask.shape[:2]:
                    suppress_mask = cv2.resize(
                        suppress_mask,
                        (valid_skin_mask.shape[1], valid_skin_mask.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                valid_skin_mask[suppress_mask > 0] = 0

        region_masks = facial_region_masks or {"full_skin": valid_skin_mask}

        region_results: List[RegionUVIndicators] = []

        for region_name, region_mask in region_masks.items():
            combined_mask = self._combine_masks(valid_skin_mask, region_mask)

            if self._mask_area(combined_mask) < 20:
                continue

            pigmentation_score, affected_area = self._estimate_pigmentation_score(
                lab=lab,
                hsv=hsv,
                mask=combined_mask,
                fitzpatrick_skin_type=fitzpatrick,
            )

            texture_score = self._estimate_texture_score(
                gray=gray,
                mask=combined_mask,
                wrinkle_fine_line_report=wrinkle_fine_line_report,
                region_name=region_name,
            )

            dullness_score = self._estimate_dullness_score(
                lab=lab,
                hsv=hsv,
                mask=combined_mask,
                fitzpatrick_skin_type=fitzpatrick,
            )

            uneven_tone_score = self._estimate_uneven_tone_score(
                lab=lab,
                mask=combined_mask,
            )

            external_pigmentation_boost = self._external_pigmentation_boost(
                pigmentation_report=pigmentation_report,
                region_name=region_name,
            )

            region_weight = float(self.config.region_weights.get(region_name, 1.0))

            score = (
                pigmentation_score * 0.45
                + texture_score * 0.22
                + dullness_score * 0.15
                + uneven_tone_score * 0.13
                + external_pigmentation_boost * 0.05
            )

            score *= region_weight
            score = self._clip_0_100(score)

            factors = self._region_contributing_factors(
                pigmentation_score=pigmentation_score,
                texture_score=texture_score,
                dullness_score=dullness_score,
                uneven_tone_score=uneven_tone_score,
                external_pigmentation_boost=external_pigmentation_boost,
            )

            confidence = self._region_confidence(
                mask=combined_mask,
                pigmentation_score=pigmentation_score,
                texture_score=texture_score,
            )

            region_results.append(
                RegionUVIndicators(
                    region=str(region_name),
                    score_0_100=score,
                    pigmentation_score_0_100=self._clip_0_100(pigmentation_score),
                    texture_score_0_100=self._clip_0_100(texture_score),
                    dullness_score_0_100=self._clip_0_100(dullness_score),
                    uneven_tone_score_0_100=self._clip_0_100(uneven_tone_score),
                    affected_area_percent=self._clip_0_100(affected_area),
                    confidence=self._clip_0_1(confidence),
                    contributing_factors=factors,
                )
            )

        if not region_results:
            region_results.append(
                RegionUVIndicators(
                    region="full_skin",
                    score_0_100=0.0,
                    pigmentation_score_0_100=0.0,
                    texture_score_0_100=0.0,
                    dullness_score_0_100=0.0,
                    uneven_tone_score_0_100=0.0,
                    affected_area_percent=0.0,
                    confidence=0.0,
                    contributing_factors=["Insufficient valid skin region for analysis"],
                )
            )

        global_scores = self._aggregate_region_scores(region_results)

        return {
            "global_scores": global_scores,
            "region_scores": region_results,
        }

    def generate_recommendations(
        self,
        uv_score_0_100: float,
        severity_level: UVSeverityLevel,
        fitzpatrick_skin_type: Union[str, FitzpatrickSkinType, None] = None,
        lifestyle_metadata: Optional[Mapping[str, Any]] = None,
        contributing_factors: Optional[Sequence[str]] = None,
        image_quality_flags: Optional[Mapping[str, Any]] = None,
    ) -> List[str]:
        """
        Generate non-medical preventive care suggestions.
        """

        fitzpatrick = self._normalize_fitzpatrick_type(fitzpatrick_skin_type)
        lifestyle_metadata = lifestyle_metadata or {}
        contributing_factors = list(contributing_factors or [])
        image_quality_flags = image_quality_flags or {}

        recommendations: List[str] = []

        recommendations.append(
            "Use a broad-spectrum sunscreen daily and reapply during prolonged outdoor exposure."
        )
        recommendations.append(
            "Use physical protection such as a cap, scarf, sunglasses, or shade during peak sun hours."
        )

        sunscreen_use = str(lifestyle_metadata.get("sunscreen_use", "unknown")).lower()
        outdoor_exposure = str(lifestyle_metadata.get("outdoor_exposure", "unknown")).lower()

        if sunscreen_use in {"rarely", "never", "no", "none"}:
            recommendations.append(
                "Because sunscreen use appears inconsistent, focus on building a simple daily sunscreen habit."
            )
        elif sunscreen_use in {"sometimes", "occasionally"}:
            recommendations.append(
                "Consider making sunscreen use more consistent, especially before commuting or outdoor work."
            )

        if outdoor_exposure in {"high", "very_high"}:
            recommendations.append(
                "For high outdoor exposure, combine sunscreen with shade breaks and protective clothing."
            )

        uv_index = self._safe_float(lifestyle_metadata.get("location_uv_index"))
        if uv_index is not None and uv_index >= 6:
            recommendations.append(
                "When the local UV index is high, reduce direct sun exposure around midday where possible."
            )

        exposure_minutes = self._safe_float(lifestyle_metadata.get("outdoor_exposure_minutes"))
        if exposure_minutes is not None and exposure_minutes >= 90:
            recommendations.append(
                "For long outdoor exposure, consider reapplication reminders and protective clothing."
            )

        if lifestyle_metadata.get("sunscreen_reapplied") is False:
            recommendations.append(
                "If outdoors for several hours, sunscreen reapplication may be needed depending on activity and sweating."
            )

        if fitzpatrick in {
            FitzpatrickSkinType.TYPE_4,
            FitzpatrickSkinType.TYPE_5,
            FitzpatrickSkinType.TYPE_6,
        }:
            recommendations.append(
                "For deeper skin tones, avoid harsh irritation and over-exfoliation because it can worsen visible dark marks."
            )

        if severity_level in {UVSeverityLevel.MODERATE, UVSeverityLevel.HIGH}:
            recommendations.append(
                "Consider dermatologist guidance if pigmentation, dark patches, or texture changes are persistent, spreading, or concerning."
            )

        if any("fine-line" in factor.lower() or "texture" in factor.lower() for factor in contributing_factors):
            recommendations.append(
                "Support the skin barrier with a gentle cleanser and moisturizer; avoid over-exfoliation."
            )

        if any("dullness" in factor.lower() for factor in contributing_factors):
            recommendations.append(
                "Maintain hydration, adequate sleep, and gentle skincare consistency to reduce dull-looking appearance."
            )

        if image_quality_flags.get("uneven_lighting"):
            recommendations.append(
                "For a more reliable scan, retake the photo in soft, even lighting without strong shadows."
            )

        return list(dict.fromkeys(recommendations))

    # -------------------------------------------------------------------------
    # Extra production features
    # -------------------------------------------------------------------------

    def validate_input_quality(
        self,
        image_bgr: ImageArray,
        lab: ImageArray,
        hsv: ImageArray,
        skin_mask: MaskArray,
        facial_region_masks: Optional[Mapping[str, MaskArray]] = None,
    ) -> JSONDict:
        """
        Validate image quality and return frontend-safe flags.
        """

        h, w = image_bgr.shape[:2]
        valid = skin_mask > 0
        skin_pixels = int(np.count_nonzero(valid))
        total_pixels = int(h * w)
        skin_coverage = skin_pixels / max(1.0, float(total_pixels))

        flags = {
            "low_resolution": min(h, w) < 256,
            "very_low_resolution": min(h, w) < self.config.min_image_size,
            "low_skin_coverage": skin_coverage < 0.10,
            "uneven_lighting": False,
            "possible_shadow_interference": False,
            "possible_overexposure": False,
            "possible_underexposure": False,
            "limited_region_masks": not bool(facial_region_masks),
            "score_penalty": 0.0,
        }

        if skin_pixels < 20:
            flags["score_penalty"] = 0.35
            return self._json_safe(flags)

        l_values = lab[:, :, 0].astype(np.float32)[valid]
        v_values = hsv[:, :, 2].astype(np.float32)[valid]

        l_mean = float(np.mean(l_values))
        l_std = float(np.std(l_values))
        dark_fraction = float(np.mean(l_values < 35))
        bright_fraction = float(np.mean(l_values > 235))
        v_dark_fraction = float(np.mean(v_values < 35))
        v_bright_fraction = float(np.mean(v_values > 245))

        flags["uneven_lighting"] = l_std > 38.0
        flags["possible_shadow_interference"] = dark_fraction > 0.10 or v_dark_fraction > 0.12
        flags["possible_overexposure"] = bright_fraction > 0.08 or v_bright_fraction > 0.10
        flags["possible_underexposure"] = l_mean < 45 or dark_fraction > 0.18

        penalty = 0.0
        if flags["low_resolution"]:
            penalty += 0.08
        if flags["low_skin_coverage"]:
            penalty += 0.15
        if flags["uneven_lighting"]:
            penalty += 0.12
        if flags["possible_shadow_interference"]:
            penalty += 0.10
        if flags["possible_overexposure"]:
            penalty += 0.08
        if flags["possible_underexposure"]:
            penalty += 0.10
        if flags["limited_region_masks"]:
            penalty += 0.04

        flags["score_penalty"] = self._clip_0_1(penalty)
        flags["skin_coverage"] = self._round_float(skin_coverage)
        flags["mean_lightness"] = self._round_float(l_mean)
        flags["lightness_std"] = self._round_float(l_std)

        return self._json_safe(flags)

    def encode_exposure_overlay(
        self,
        image_bgr: ImageArray,
        heatmap_0_100: ImageArray,
        skin_mask: Optional[MaskArray] = None,
    ) -> JSONDict:
        """
        Return base64 heatmap and overlay for frontend use.

        Base64 strings are plain strings, safe for FastAPI JSON responses.
        """

        heatmap_norm = np.clip(heatmap_0_100, 0, 100)
        heatmap_uint8 = ((heatmap_norm / 100.0) * 255.0).astype(np.uint8)

        if skin_mask is not None:
            skin_mask = self._ensure_binary_mask(skin_mask)
            heatmap_uint8 = cv2.bitwise_and(heatmap_uint8, heatmap_uint8, mask=skin_mask)

        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        alpha = self._clip_0_1(self.config.overlay_alpha)
        overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, colored_heatmap, alpha, 0)

        if skin_mask is not None:
            inverse = cv2.bitwise_not(skin_mask)
            background = cv2.bitwise_and(image_bgr, image_bgr, mask=inverse)
            foreground = cv2.bitwise_and(overlay, overlay, mask=skin_mask)
            overlay = cv2.add(background, foreground)

        return {
            "heatmap_base64_jpeg": self._image_to_base64_jpeg(colored_heatmap),
            "overlay_base64_jpeg": self._image_to_base64_jpeg(overlay),
            "encoding": "base64_jpeg",
            "overlay_alpha": self._round_float(alpha),
        }

    def compare_with_previous_scan(
        self,
        current_score_0_100: float,
        current_region_scores: Sequence[RegionUVIndicators],
        previous_uv_reports: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> JSONDict:
        """
        Compare current score with previous scans.

        Accepts previous reports generated by this module.
        """

        if not previous_uv_reports:
            return {
                "available": False,
                "message": "No previous UV visual indicator reports provided for comparison.",
            }

        valid_previous_scores: List[float] = []
        latest_report: Optional[Mapping[str, Any]] = None

        for report in previous_uv_reports:
            score = self._safe_float(report.get("uv_damage_score_0_100"))
            if score is not None:
                valid_previous_scores.append(score)
                latest_report = report

        if not valid_previous_scores:
            return {
                "available": False,
                "message": "Previous reports were provided, but no valid previous UV scores were found.",
            }

        previous_score = valid_previous_scores[-1]
        average_previous_score = float(np.mean(valid_previous_scores))
        score_change = current_score_0_100 - previous_score

        if score_change >= 8:
            status = "increased"
            message = "Visible UV-damage-like indicators appear higher than the previous scan."
        elif score_change <= -8:
            status = "decreased"
            message = "Visible UV-damage-like indicators appear lower than the previous scan."
        else:
            status = "stable"
            message = "Visible UV-damage-like indicators appear broadly stable compared with the previous scan."

        current_region_map = {
            item.region: item.score_0_100
            for item in current_region_scores
        }

        previous_region_map: Dict[str, float] = {}
        if latest_report:
            previous_regions = latest_report.get("region_wise_uv_indicator_scores", [])
            if isinstance(previous_regions, Sequence):
                for item in previous_regions:
                    if not isinstance(item, Mapping):
                        continue
                    region = str(item.get("region", "unknown"))
                    score = self._safe_float(item.get("score_0_100"))
                    if score is not None:
                        previous_region_map[region] = score

        region_changes: List[JSONDict] = []
        for region, current_region_score in current_region_map.items():
            prev = previous_region_map.get(region)
            if prev is None:
                continue
            region_changes.append(
                {
                    "region": region,
                    "previous_score_0_100": self._round_float(prev),
                    "current_score_0_100": self._round_float(current_region_score),
                    "change": self._round_float(current_region_score - prev),
                }
            )

        region_changes.sort(key=lambda x: abs(float(x["change"])), reverse=True)

        return self._json_safe(
            {
                "available": True,
                "previous_score_0_100": self._round_float(previous_score),
                "average_previous_score_0_100": self._round_float(average_previous_score),
                "current_score_0_100": self._round_float(current_score_0_100),
                "score_change": self._round_float(score_change),
                "status": status,
                "message": message,
                "region_changes": region_changes[:6],
                "previous_report_count": len(valid_previous_scores),
            }
        )

    def export_frontend_payload(
        self,
        report_summary: Mapping[str, Any],
        exposure_map: Mapping[str, Any],
    ) -> JSONDict:
        """
        Compact payload useful for frontend cards/widgets.
        """

        return self._json_safe(
            {
                "card_title": "UV-like Visual Indicators",
                "score": self._round_float(report_summary.get("uv_damage_score_0_100")),
                "severity": report_summary.get("severity_level"),
                "confidence": self._round_float(report_summary.get("confidence")),
                "top_regions": report_summary.get("affected_regions", [])[:3],
                "hotspots": exposure_map.get("hotspots", [])[:3],
                "has_visual_overlay": bool(exposure_map.get("overlay_base64_jpeg")),
                "display_disclaimer": "AI-estimated visual indicators only, not a diagnosis.",
            }
        )

    # -------------------------------------------------------------------------
    # Image preparation
    # -------------------------------------------------------------------------

    def _validate_and_prepare_image(self, image: ImageArray) -> ImageArray:
        if image is None:
            raise ValueError("Input image is None")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array / OpenCV image")

        if image.ndim not in {2, 3}:
            raise ValueError(f"Unsupported image dimensions: {image.ndim}")

        if image.size == 0:
            raise ValueError("Input image is empty")

        if image.ndim == 2:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 1:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 3:
            image_bgr = image.copy()
        elif image.shape[2] == 4:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError(f"Unsupported image channel count: {image.shape[2]}")

        h, w = image_bgr.shape[:2]
        if min(h, w) < self.config.min_image_size:
            raise ValueError(
                f"Image too small for reliable analysis. Minimum side must be "
                f"{self.config.min_image_size}px, got {w}x{h}."
            )

        if image_bgr.dtype != np.uint8:
            image_bgr = np.clip(image_bgr, 0, 255).astype(np.uint8)

        return image_bgr

    def _resize_if_needed(self, image_bgr: ImageArray) -> Tuple[ImageArray, float]:
        h, w = image_bgr.shape[:2]
        max_side = max(h, w)

        if max_side <= self.config.resize_max_side:
            return image_bgr, 1.0

        scale = self.config.resize_max_side / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _prepare_skin_mask(
        self,
        skin_mask: Optional[MaskArray],
        target_shape: Tuple[int, int],
    ) -> MaskArray:
        h, w = target_shape

        if skin_mask is None:
            return np.ones((h, w), dtype=np.uint8) * 255

        mask = self._ensure_binary_mask(skin_mask)

        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        kernel = np.ones((3, 3), dtype=np.uint8)

        if self.config.skin_mask_erode_iterations > 0:
            mask = cv2.erode(mask, kernel, iterations=self.config.skin_mask_erode_iterations)

        if self.config.skin_mask_dilate_iterations > 0:
            mask = cv2.dilate(mask, kernel, iterations=self.config.skin_mask_dilate_iterations)

        return self._ensure_binary_mask(mask)

    def _prepare_region_masks(
        self,
        facial_region_masks: Optional[Mapping[str, MaskArray]],
        target_shape: Tuple[int, int],
    ) -> Optional[Dict[str, MaskArray]]:
        if not facial_region_masks:
            return None

        h, w = target_shape
        prepared: Dict[str, MaskArray] = {}

        for region_name, mask in facial_region_masks.items():
            if mask is None:
                continue

            binary = self._ensure_binary_mask(mask)

            if binary.shape[:2] != (h, w):
                binary = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)

            prepared[str(region_name)] = self._ensure_binary_mask(binary)

        return prepared or None

    # -------------------------------------------------------------------------
    # False-positive suppression
    # -------------------------------------------------------------------------

    def _build_false_positive_masks(
        self,
        image_bgr: ImageArray,
        lab: ImageArray,
        hsv: ImageArray,
        gray: ImageArray,
        skin_mask: MaskArray,
    ) -> Dict[str, MaskArray]:
        masks: Dict[str, MaskArray] = {}

        if self.config.enable_shadow_suppression:
            masks["shadow_like_regions"] = self._detect_shadow_like_regions(
                lab=lab,
                hsv=hsv,
                skin_mask=skin_mask,
            )

        if self.config.enable_hair_like_suppression:
            masks["hair_like_regions"] = self._detect_hair_like_regions(
                gray=gray,
                hsv=hsv,
                skin_mask=skin_mask,
            )

        if self.config.enable_overexposure_penalty:
            masks["overexposed_regions"] = self._detect_overexposed_regions(
                lab=lab,
                hsv=hsv,
                skin_mask=skin_mask,
            )

        return masks

    def _detect_shadow_like_regions(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        valid = skin_mask > 0
        out = np.zeros(skin_mask.shape, dtype=np.uint8)

        if np.count_nonzero(valid) < 20:
            return out

        lightness = lab[:, :, 0].astype(np.float32)
        v = hsv[:, :, 2].astype(np.float32)

        l_values = lightness[valid]
        v_values = v[valid]

        l_thresh = np.percentile(l_values, 8)
        v_thresh = np.percentile(v_values, 8)

        shadow = (lightness < l_thresh) & (v < v_thresh) & valid

        out[shadow] = 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=1)

        return out

    def _detect_hair_like_regions(
        self,
        gray: ImageArray,
        hsv: ImageArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        valid = skin_mask > 0
        out = np.zeros(skin_mask.shape, dtype=np.uint8)

        if np.count_nonzero(valid) < 20:
            return out

        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)

        dark_threshold = np.percentile(v[valid], 7)
        hair_candidate = (v < dark_threshold) & (s > 25) & valid

        edges = cv2.Canny(gray, 40, 120)
        hair_candidate = hair_candidate & (edges > 0)

        out[hair_candidate] = 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        out = cv2.dilate(out, kernel, iterations=1)

        return out

    def _detect_overexposed_regions(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        skin_mask: MaskArray,
    ) -> MaskArray:
        lightness = lab[:, :, 0]
        v = hsv[:, :, 2]

        out = np.zeros(skin_mask.shape, dtype=np.uint8)
        out[((lightness > 238) | (v > 248)) & (skin_mask > 0)] = 255

        kernel = np.ones((3, 3), dtype=np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=1)

        return out

    # -------------------------------------------------------------------------
    # Core CV metrics
    # -------------------------------------------------------------------------

    def _estimate_pigmentation_score(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        mask: MaskArray,
        fitzpatrick_skin_type: FitzpatrickSkinType,
    ) -> Tuple[float, float]:
        """
        Estimate sun-spot / pigmentation-like visual indicators.
        """

        l_channel = lab[:, :, 0].astype(np.float32)
        b_channel = lab[:, :, 2].astype(np.float32)
        s_channel = hsv[:, :, 1].astype(np.float32)
        v_channel = hsv[:, :, 2].astype(np.float32)

        valid = mask > 0
        if np.count_nonzero(valid) < 20:
            return 0.0, 0.0

        local_window = self._ensure_odd(self.config.local_window_size)
        local_mean_l = cv2.GaussianBlur(l_channel, (local_window, local_window), 0)
        local_std_l = self._local_std(l_channel, local_window)

        dark_deviation = local_mean_l - l_channel
        adaptive_dark = dark_deviation > np.maximum(6.0, local_std_l * 0.75)

        brownish_signal = (
            (b_channel > np.percentile(b_channel[valid], 55))
            & (s_channel > np.percentile(s_channel[valid], 45))
            & (v_channel < np.percentile(v_channel[valid], 80))
        )

        if fitzpatrick_skin_type in {
            FitzpatrickSkinType.TYPE_4,
            FitzpatrickSkinType.TYPE_5,
            FitzpatrickSkinType.TYPE_6,
        }:
            adaptive_dark = dark_deviation > np.maximum(8.0, local_std_l * 0.9)

        candidate = adaptive_dark & brownish_signal & valid

        candidate_mask = np.zeros(mask.shape, dtype=np.uint8)
        candidate_mask[candidate] = 255
        candidate_mask = self._clean_candidate_mask(candidate_mask)

        area_ratio = float(np.count_nonzero(candidate_mask)) / max(1.0, float(np.count_nonzero(valid)))
        affected_area_percent = area_ratio * 100.0

        spot_count_score = self._spot_count_score(candidate_mask, valid_area=np.count_nonzero(valid))
        area_score = self._clip_0_100(affected_area_percent * 4.2)

        contrast_values = dark_deviation[candidate] if np.any(candidate) else np.array([], dtype=np.float32)
        contrast_score = 0.0
        if contrast_values.size > 0:
            contrast_score = self._clip_0_100(float(np.mean(contrast_values)) * 4.0)

        pigmentation_score = (
            area_score * 0.45
            + spot_count_score * 0.35
            + contrast_score * 0.20
        )

        return self._clip_0_100(pigmentation_score), self._clip_0_100(affected_area_percent)

    def _estimate_texture_score(
        self,
        gray: ImageArray,
        mask: MaskArray,
        wrinkle_fine_line_report: Optional[Mapping[str, Any]],
        region_name: str,
    ) -> float:
        """
        Estimate texture roughness / fine-line correlation.
        """

        valid = mask > 0
        if np.count_nonzero(valid) < 20:
            return 0.0

        gray_eq = self._clahe_gray(gray)

        lap = cv2.Laplacian(gray_eq, cv2.CV_32F, ksize=3)
        lap_abs = np.abs(lap)

        edges = cv2.Canny(gray_eq, 45, 120)
        edges = cv2.bitwise_and(edges, edges, mask=mask)

        lap_mean = float(np.mean(lap_abs[valid]))
        edge_density = float(np.count_nonzero(edges)) / max(1.0, float(np.count_nonzero(valid)))

        lap_score = self._clip_0_100(lap_mean * 2.2)
        edge_score = self._clip_0_100(edge_density * 900.0)

        external_line_boost = self._external_wrinkle_fine_line_boost(
            wrinkle_fine_line_report=wrinkle_fine_line_report,
            region_name=region_name,
        )

        texture_score = lap_score * 0.45 + edge_score * 0.4 + external_line_boost * 0.15

        return self._clip_0_100(texture_score)

    def _estimate_dullness_score(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        mask: MaskArray,
        fitzpatrick_skin_type: FitzpatrickSkinType,
    ) -> float:
        """
        Estimate dullness-like visual indicator using relative brightness and saturation.
        """

        valid = mask > 0
        if np.count_nonzero(valid) < 20:
            return 0.0

        l_values = lab[:, :, 0].astype(np.float32)[valid]
        s_values = hsv[:, :, 1].astype(np.float32)[valid]
        v_values = hsv[:, :, 2].astype(np.float32)[valid]

        l_median = float(np.median(l_values))
        v_median = float(np.median(v_values))
        s_median = float(np.median(s_values))

        l_spread = float(np.std(l_values))
        v_spread = float(np.std(v_values))

        low_l_fraction = float(np.mean(l_values < (l_median - 0.45 * max(l_spread, 1.0))))
        low_v_fraction = float(np.mean(v_values < (v_median - 0.35 * max(v_spread, 1.0))))

        saturation_penalty = self._clip_0_100(max(0.0, s_median - 55.0) * 0.7)
        dark_fraction_score = self._clip_0_100((low_l_fraction + low_v_fraction) * 65.0)

        dullness_score = dark_fraction_score * 0.75 + saturation_penalty * 0.25

        if fitzpatrick_skin_type in {
            FitzpatrickSkinType.TYPE_4,
            FitzpatrickSkinType.TYPE_5,
            FitzpatrickSkinType.TYPE_6,
        }:
            dullness_score *= 0.88

        return self._clip_0_100(dullness_score)

    def _estimate_uneven_tone_score(self, lab: ImageArray, mask: MaskArray) -> float:
        """
        Estimate uneven tone using LAB distribution within region.
        """

        valid = mask > 0
        if np.count_nonzero(valid) < 20:
            return 0.0

        l_values = lab[:, :, 0].astype(np.float32)[valid]
        a_values = lab[:, :, 1].astype(np.float32)[valid]
        b_values = lab[:, :, 2].astype(np.float32)[valid]

        l_iqr = float(np.percentile(l_values, 75) - np.percentile(l_values, 25))
        a_iqr = float(np.percentile(a_values, 75) - np.percentile(a_values, 25))
        b_iqr = float(np.percentile(b_values, 75) - np.percentile(b_values, 25))

        tone_variation = l_iqr * 0.55 + a_iqr * 0.2 + b_iqr * 0.25

        return self._clip_0_100(tone_variation * 3.0)

    # -------------------------------------------------------------------------
    # External report integration
    # -------------------------------------------------------------------------

    def _external_pigmentation_boost(
        self,
        pigmentation_report: Optional[Mapping[str, Any]],
        region_name: str,
    ) -> float:
        if not pigmentation_report:
            return 0.0

        keys = [
            "pigmentation_score_0_100",
            "affected_area_percentage",
            "severity_score_0_100",
            "overall_score_0_100",
        ]

        global_candidates: List[float] = []
        for key in keys:
            value = self._safe_float(pigmentation_report.get(key))
            if value is not None:
                global_candidates.append(value)

        region_candidates: List[float] = []
        region_data = (
            pigmentation_report.get("region_wise_pigmentation_score")
            or pigmentation_report.get("region_scores")
            or pigmentation_report.get("region_wise_scores")
        )

        if isinstance(region_data, Mapping):
            region_value = region_data.get(region_name)
            if isinstance(region_value, Mapping):
                for key in keys:
                    value = self._safe_float(region_value.get(key))
                    if value is not None:
                        region_candidates.append(value)
            else:
                value = self._safe_float(region_value)
                if value is not None:
                    region_candidates.append(value)

        elif isinstance(region_data, Sequence) and not isinstance(region_data, (str, bytes)):
            for item in region_data:
                if not isinstance(item, Mapping):
                    continue
                if str(item.get("region", "")).lower() == region_name.lower():
                    for key in keys:
                        value = self._safe_float(item.get(key))
                        if value is not None:
                            region_candidates.append(value)

        candidates = region_candidates or global_candidates
        if not candidates:
            return 0.0

        return self._clip_0_100(float(np.mean(candidates)))

    def _external_wrinkle_fine_line_boost(
        self,
        wrinkle_fine_line_report: Optional[Mapping[str, Any]],
        region_name: str,
    ) -> float:
        if not wrinkle_fine_line_report:
            return 0.0

        keys = [
            "fine_line_score",
            "fine_line_score_0_100",
            "wrinkle_score",
            "wrinkle_score_0_100",
            "skin_age_proxy_score_0_100",
        ]

        global_candidates: List[float] = []
        for key in keys:
            value = self._safe_float(wrinkle_fine_line_report.get(key))
            if value is not None:
                global_candidates.append(value)

        region_candidates: List[float] = []
        region_data = (
            wrinkle_fine_line_report.get("region_wise_fine_line_metrics")
            or wrinkle_fine_line_report.get("region_wise_wrinkle_metrics")
            or wrinkle_fine_line_report.get("region_scores")
        )

        if isinstance(region_data, Mapping):
            region_value = region_data.get(region_name)
            if isinstance(region_value, Mapping):
                for key in keys:
                    value = self._safe_float(region_value.get(key))
                    if value is not None:
                        region_candidates.append(value)
            else:
                value = self._safe_float(region_value)
                if value is not None:
                    region_candidates.append(value)

        elif isinstance(region_data, Sequence) and not isinstance(region_data, (str, bytes)):
            for item in region_data:
                if not isinstance(item, Mapping):
                    continue
                if str(item.get("region", "")).lower() == region_name.lower():
                    for key in keys:
                        value = self._safe_float(item.get(key))
                        if value is not None:
                            region_candidates.append(value)

        candidates = region_candidates or global_candidates
        if not candidates:
            return 0.0

        return self._clip_0_100(float(np.mean(candidates)))

    # -------------------------------------------------------------------------
    # Lifestyle metadata
    # -------------------------------------------------------------------------

    def _lifestyle_uv_risk_score(
        self,
        lifestyle_metadata: Optional[Mapping[str, Any]],
    ) -> float:
        if not lifestyle_metadata:
            return 35.0

        score = 0.0
        total_weight = 0.0

        sunscreen_use = str(lifestyle_metadata.get("sunscreen_use", "unknown")).lower()
        sunscreen_map = {
            "daily": 15.0,
            "regular": 20.0,
            "sometimes": 45.0,
            "occasionally": 50.0,
            "rarely": 75.0,
            "never": 90.0,
            "no": 90.0,
            "none": 90.0,
            "unknown": 40.0,
        }
        score += sunscreen_map.get(sunscreen_use, 40.0) * 0.28
        total_weight += 0.28

        outdoor_exposure = str(lifestyle_metadata.get("outdoor_exposure", "unknown")).lower()
        exposure_map = {
            "low": 20.0,
            "moderate": 50.0,
            "medium": 50.0,
            "high": 80.0,
            "very_high": 92.0,
            "unknown": 40.0,
        }
        score += exposure_map.get(outdoor_exposure, 40.0) * 0.24
        total_weight += 0.24

        recent_sun_exposure = str(lifestyle_metadata.get("recent_sun_exposure", "unknown")).lower()
        recent_map = {
            "low": 20.0,
            "moderate": 50.0,
            "medium": 50.0,
            "high": 78.0,
            "very_high": 90.0,
            "unknown": 40.0,
        }
        score += recent_map.get(recent_sun_exposure, 40.0) * 0.13
        total_weight += 0.13

        uv_index = self._safe_float(lifestyle_metadata.get("location_uv_index"))
        if uv_index is not None:
            uv_index_score = self._clip_0_100((uv_index / 11.0) * 100.0)
            score += uv_index_score * 0.18
            total_weight += 0.18

        exposure_minutes = self._safe_float(lifestyle_metadata.get("outdoor_exposure_minutes"))
        if exposure_minutes is not None:
            minute_score = self._clip_0_100((exposure_minutes / 180.0) * 100.0)
            score += minute_score * 0.10
            total_weight += 0.10

        occupation_outdoor = lifestyle_metadata.get("occupation_outdoor")
        if isinstance(occupation_outdoor, bool):
            score += (75.0 if occupation_outdoor else 25.0) * 0.05
            total_weight += 0.05

        sunscreen_reapplied = lifestyle_metadata.get("sunscreen_reapplied")
        if isinstance(sunscreen_reapplied, bool):
            score += (25.0 if sunscreen_reapplied else 70.0) * 0.02
            total_weight += 0.02

        if total_weight <= 0:
            return 35.0

        return self._clip_0_100(score / total_weight)

    # -------------------------------------------------------------------------
    # Aggregation and interpretation
    # -------------------------------------------------------------------------

    def _aggregate_region_scores(
        self,
        region_results: Sequence[RegionUVIndicators],
    ) -> JSONDict:
        if not region_results:
            return {
                "combined_score_0_100": 0.0,
                "pigmentation_score_0_100": 0.0,
                "texture_score_0_100": 0.0,
                "dullness_score_0_100": 0.0,
                "uneven_tone_score_0_100": 0.0,
            }

        weighted_scores: List[float] = []
        pigmentation_scores: List[float] = []
        texture_scores: List[float] = []
        dullness_scores: List[float] = []
        uneven_scores: List[float] = []

        for region in region_results:
            weight = float(self.config.region_weights.get(region.region, 1.0))
            weighted_scores.append(region.score_0_100 * weight)
            pigmentation_scores.append(region.pigmentation_score_0_100 * weight)
            texture_scores.append(region.texture_score_0_100 * weight)
            dullness_scores.append(region.dullness_score_0_100 * weight)
            uneven_scores.append(region.uneven_tone_score_0_100 * weight)

        return {
            "combined_score_0_100": self._clip_0_100(float(np.mean(weighted_scores))),
            "pigmentation_score_0_100": self._clip_0_100(float(np.mean(pigmentation_scores))),
            "texture_score_0_100": self._clip_0_100(float(np.mean(texture_scores))),
            "dullness_score_0_100": self._clip_0_100(float(np.mean(dullness_scores))),
            "uneven_tone_score_0_100": self._clip_0_100(float(np.mean(uneven_scores))),
        }

    def _score_to_severity(self, score: float) -> UVSeverityLevel:
        if score < 25:
            return UVSeverityLevel.LOW
        if score < 50:
            return UVSeverityLevel.MILD
        if score < 75:
            return UVSeverityLevel.MODERATE
        return UVSeverityLevel.HIGH

    def _extract_affected_regions(
        self,
        region_scores: Sequence[RegionUVIndicators],
        min_score: float = 35.0,
    ) -> List[JSONDict]:
        affected = [
            {
                "region": item.region,
                "score_0_100": self._round_float(item.score_0_100),
                "affected_area_percent": self._round_float(item.affected_area_percent),
                "confidence": self._round_float(item.confidence),
            }
            for item in region_scores
            if item.score_0_100 >= min_score
        ]

        affected.sort(key=lambda x: x["score_0_100"], reverse=True)
        return affected

    def _generate_contributing_factors(
        self,
        combined_metrics: Mapping[str, Any],
        lifestyle_metadata: Optional[Mapping[str, Any]],
        lighting_quality: Mapping[str, Any],
        image_quality_flags: Mapping[str, Any],
    ) -> List[str]:
        factors: List[str] = []

        global_scores = combined_metrics.get("global_scores", {})

        if float(global_scores.get("pigmentation_score_0_100", 0.0)) >= 35:
            factors.append("Uneven pigmentation and dark-spot-like visual indicators")

        if float(global_scores.get("texture_score_0_100", 0.0)) >= 35:
            factors.append("Texture roughness or fine-line-correlated visual indicators")

        if float(global_scores.get("dullness_score_0_100", 0.0)) >= 35:
            factors.append("Dullness-like visual appearance in visible skin regions")

        if float(global_scores.get("uneven_tone_score_0_100", 0.0)) >= 35:
            factors.append("Uneven skin-tone distribution")

        if lifestyle_metadata:
            sunscreen_use = str(lifestyle_metadata.get("sunscreen_use", "unknown")).lower()
            if sunscreen_use in {"sometimes", "occasionally", "rarely", "never", "no", "none"}:
                factors.append("Lifestyle metadata indicates inconsistent sunscreen use")

            outdoor_exposure = str(lifestyle_metadata.get("outdoor_exposure", "unknown")).lower()
            if outdoor_exposure in {"high", "very_high"}:
                factors.append("Lifestyle metadata indicates high outdoor exposure")

            uv_index = self._safe_float(lifestyle_metadata.get("location_uv_index"))
            if uv_index is not None and uv_index >= 6:
                factors.append("Provided location UV index is elevated")

        if lighting_quality.get("quality") in {"uneven", "poor"}:
            factors.append("Uneven or poor lighting may affect the visual estimate")

        if image_quality_flags.get("possible_shadow_interference"):
            factors.append("Possible shadow interference detected")

        if image_quality_flags.get("possible_overexposure"):
            factors.append("Possible overexposure detected")

        if image_quality_flags.get("low_skin_coverage"):
            factors.append("Limited visible skin area may reduce estimate reliability")

        if not factors:
            factors.append("Low visible UV-damage-like indicators detected from the provided image")

        return factors

    def _region_contributing_factors(
        self,
        pigmentation_score: float,
        texture_score: float,
        dullness_score: float,
        uneven_tone_score: float,
        external_pigmentation_boost: float,
    ) -> List[str]:
        factors: List[str] = []

        if pigmentation_score >= 35:
            factors.append("pigmentation-like spots or uneven color")
        if texture_score >= 35:
            factors.append("texture roughness or fine-line-like patterns")
        if dullness_score >= 35:
            factors.append("dullness-like appearance")
        if uneven_tone_score >= 35:
            factors.append("uneven tone distribution")
        if external_pigmentation_boost >= 35:
            factors.append("pigmentation report correlation")

        if not factors:
            factors.append("low visible indicator level")

        return factors

    def _generate_notable_patterns(
        self,
        region_scores: Sequence[RegionUVIndicators],
        contributing_factors: Sequence[str],
    ) -> List[str]:
        patterns: List[str] = []

        score_map = {item.region: item.score_0_100 for item in region_scores}

        left_cheek = score_map.get("left_cheek")
        right_cheek = score_map.get("right_cheek")
        forehead = score_map.get("forehead")
        nose = score_map.get("nose", score_map.get("nose_bridge"))

        if left_cheek is not None and right_cheek is not None:
            avg_cheek = (left_cheek + right_cheek) / 2.0
            if avg_cheek >= 40:
                patterns.append("cheek-dominant sun-exposure-like pigmentation pattern")
            if abs(left_cheek - right_cheek) <= 12 and avg_cheek >= 35:
                patterns.append("bilateral cheek similarity in UV-like visual indicators")

        if forehead is not None and forehead >= 40:
            patterns.append("forehead sun-exposure-like visual pattern")

        if nose is not None and nose >= 40:
            patterns.append("nose bridge exposure-like visual pattern")

        if any("Texture" in factor or "fine-line" in factor for factor in contributing_factors):
            patterns.append("pigmentation and texture/fine-line correlation")

        if not patterns:
            patterns.append("no strong region-specific UV-like pattern detected")

        return list(dict.fromkeys(patterns))

    def _generate_explanation(
        self,
        uv_score: float,
        severity_level: UVSeverityLevel,
        affected_regions: Sequence[Mapping[str, Any]],
        contributing_factors: Sequence[str],
        confidence: float,
        image_quality_flags: Mapping[str, Any],
    ) -> str:
        if affected_regions:
            top_regions = ", ".join(str(r["region"]) for r in affected_regions[:3])
        else:
            top_regions = "no strongly affected region"

        quality_note = ""
        if image_quality_flags.get("uneven_lighting") or image_quality_flags.get("possible_shadow_interference"):
            quality_note = " Image quality flags suggest lighting or shadow may affect reliability."

        return (
            f"The UV-damage-like visual indicator score is {self._round_float(uv_score)} "
            f"with a '{severity_level.value}' visual severity level. The strongest visible "
            f"regions are: {top_regions}. Main contributing factors include: "
            f"{'; '.join(contributing_factors[:4])}. Confidence is "
            f"{self._round_float(confidence)} and depends on skin visibility, lighting quality, "
            f"facial-region coverage, and optional pigmentation/fine-line/lifestyle inputs."
            f"{quality_note}"
        )

    # -------------------------------------------------------------------------
    # Confidence and lighting
    # -------------------------------------------------------------------------

    def _estimate_lighting_quality(
        self,
        lab: ImageArray,
        hsv: ImageArray,
        skin_mask: MaskArray,
    ) -> JSONDict:
        valid = skin_mask > 0
        total_pixels = skin_mask.size
        skin_pixels = int(np.count_nonzero(valid))
        skin_coverage = skin_pixels / max(1.0, float(total_pixels))

        if skin_pixels < 20:
            return {
                "quality": "poor",
                "skin_coverage": 0.0,
                "brightness_variation": None,
                "score_penalty": 0.35,
            }

        l_values = lab[:, :, 0].astype(np.float32)[valid]
        v_values = hsv[:, :, 2].astype(np.float32)[valid]

        brightness_variation = float(np.std(l_values))
        l_mean = float(np.mean(l_values))
        v_mean = float(np.mean(v_values))

        if skin_coverage < 0.08:
            quality = "poor"
            penalty = 0.30
        elif brightness_variation > 42:
            quality = "uneven"
            penalty = self.config.uneven_lighting_penalty_strength
        elif l_mean < 45 or l_mean > 225 or v_mean < 45 or v_mean > 245:
            quality = "poor"
            penalty = 0.28
        elif brightness_variation > 32:
            quality = "moderate"
            penalty = 0.12
        else:
            quality = "good"
            penalty = 0.0

        return {
            "quality": quality,
            "skin_coverage": self._round_float(skin_coverage),
            "brightness_variation": self._round_float(brightness_variation),
            "mean_lightness": self._round_float(l_mean),
            "mean_value": self._round_float(v_mean),
            "score_penalty": self._round_float(penalty),
        }

    def _calculate_confidence(
        self,
        skin_mask: MaskArray,
        lighting_quality: Mapping[str, Any],
        image_quality_flags: Mapping[str, Any],
        region_scores: Sequence[RegionUVIndicators],
        pigmentation_report: Optional[Mapping[str, Any]],
        wrinkle_fine_line_report: Optional[Mapping[str, Any]],
        lifestyle_metadata: Optional[Mapping[str, Any]],
    ) -> float:
        skin_coverage = float(lighting_quality.get("skin_coverage", 0.0))
        quality = str(lighting_quality.get("quality", "poor"))

        confidence = 0.45

        if skin_coverage >= self.config.min_skin_coverage_for_good_confidence:
            confidence += 0.18
        elif skin_coverage >= 0.10:
            confidence += 0.08
        else:
            confidence -= 0.15

        if quality == "good":
            confidence += 0.18
        elif quality == "moderate":
            confidence += 0.08
        elif quality == "uneven":
            confidence -= 0.08
        else:
            confidence -= 0.18

        if len(region_scores) >= 3:
            confidence += 0.08

        if pigmentation_report:
            confidence += 0.06

        if wrinkle_fine_line_report:
            confidence += 0.04

        if lifestyle_metadata:
            confidence += 0.04

        if image_quality_flags.get("low_resolution"):
            confidence -= 0.06
        if image_quality_flags.get("possible_shadow_interference"):
            confidence -= 0.08
        if image_quality_flags.get("possible_overexposure"):
            confidence -= 0.06
        if image_quality_flags.get("low_skin_coverage"):
            confidence -= 0.10

        region_confidences = [r.confidence for r in region_scores if r.confidence is not None]
        if region_confidences:
            confidence = confidence * 0.75 + float(np.mean(region_confidences)) * 0.25

        return self._clip_0_1(confidence)

    def _region_confidence(
        self,
        mask: MaskArray,
        pigmentation_score: float,
        texture_score: float,
    ) -> float:
        area = self._mask_area(mask)
        area_factor = min(1.0, area / 8000.0)

        signal_factor = 0.5
        if pigmentation_score > 10 or texture_score > 10:
            signal_factor = 0.7
        if pigmentation_score > 35 or texture_score > 35:
            signal_factor = 0.82

        return self._clip_0_1(0.35 + area_factor * 0.35 + signal_factor * 0.30)

    # -------------------------------------------------------------------------
    # Mask / morphology helpers
    # -------------------------------------------------------------------------

    def _ensure_binary_mask(self, mask: MaskArray) -> MaskArray:
        if not isinstance(mask, np.ndarray):
            raise TypeError("Mask must be a NumPy array")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        if mask.dtype != np.uint8:
            mask = np.clip(mask, 0, 255).astype(np.uint8)

        _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
        return binary

    def _combine_masks(self, mask_a: MaskArray, mask_b: MaskArray) -> MaskArray:
        mask_a = self._ensure_binary_mask(mask_a)
        mask_b = self._ensure_binary_mask(mask_b)

        if mask_a.shape != mask_b.shape:
            mask_b = cv2.resize(
                mask_b,
                (mask_a.shape[1], mask_a.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        return cv2.bitwise_and(mask_a, mask_b)

    def _clean_candidate_mask(self, candidate_mask: MaskArray) -> MaskArray:
        h, w = candidate_mask.shape[:2]
        image_area = h * w

        min_area = max(3, int(image_area * self.config.dark_spot_min_area_ratio))
        max_area = max(min_area + 1, int(image_area * self.config.dark_spot_max_area_ratio))

        kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

        output = np.zeros_like(cleaned)

        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                output[labels == label_idx] = 255

        return output

    def _spot_count_score(self, candidate_mask: MaskArray, valid_area: int) -> float:
        if valid_area <= 0:
            return 0.0

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)

        count = 0
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area > 0:
                count += 1

        density = count / max(1.0, valid_area / 10000.0)
        return self._clip_0_100(density * 12.0)

    def _extract_hotspots_from_heatmap(
        self,
        heatmap: ImageArray,
        skin_mask: MaskArray,
        facial_region_masks: Optional[Mapping[str, MaskArray]],
    ) -> List[JSONDict]:
        hotspots: List[JSONDict] = []

        threshold = 45.0
        hot_mask = np.zeros_like(skin_mask, dtype=np.uint8)
        hot_mask[(heatmap >= threshold) & (skin_mask > 0)] = 255

        if facial_region_masks:
            for region_name, region_mask in facial_region_masks.items():
                combined = self._combine_masks(hot_mask, region_mask)
                if np.count_nonzero(combined) == 0:
                    continue

                values = heatmap[combined > 0]
                hotspots.append(
                    {
                        "region": str(region_name),
                        "mean_intensity_0_100": self._round_float(float(np.mean(values))),
                        "max_intensity_0_100": self._round_float(float(np.max(values))),
                        "area_percent_of_skin": self._round_float(
                            100.0
                            * float(np.count_nonzero(combined))
                            / max(1.0, float(np.count_nonzero(skin_mask)))
                        ),
                    }
                )
        else:
            if np.count_nonzero(hot_mask) > 0:
                values = heatmap[hot_mask > 0]
                hotspots.append(
                    {
                        "region": "full_skin",
                        "mean_intensity_0_100": self._round_float(float(np.mean(values))),
                        "max_intensity_0_100": self._round_float(float(np.max(values))),
                        "area_percent_of_skin": self._round_float(
                            100.0
                            * float(np.count_nonzero(hot_mask))
                            / max(1.0, float(np.count_nonzero(skin_mask)))
                        ),
                    }
                )

        hotspots.sort(key=lambda x: x["mean_intensity_0_100"], reverse=True)
        return hotspots

    # -------------------------------------------------------------------------
    # Math / CV helpers
    # -------------------------------------------------------------------------

    def _clahe_gray(self, gray: ImageArray) -> ImageArray:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def _local_std(self, channel: ImageArray, window_size: int) -> ImageArray:
        channel = channel.astype(np.float32)
        mean = cv2.GaussianBlur(channel, (window_size, window_size), 0)
        mean_sq = cv2.GaussianBlur(channel * channel, (window_size, window_size), 0)
        variance = np.maximum(mean_sq - mean * mean, 0.0)
        return np.sqrt(variance)

    def _mask_area(self, mask: MaskArray) -> int:
        return int(np.count_nonzero(mask > 0))

    def _ensure_odd(self, value: int) -> int:
        value = max(3, int(value))
        return value if value % 2 == 1 else value + 1

    def _safe_float(self, value: Any) -> Optional[float]:
        if value is None:
            return None

        try:
            result = float(value)
        except (TypeError, ValueError):
            return None

        if math.isnan(result) or math.isinf(result):
            return None

        return result

    def _clip_0_100(self, value: float) -> float:
        return float(max(0.0, min(100.0, value)))

    def _clip_0_1(self, value: float) -> float:
        return float(max(0.0, min(1.0, value)))

    def _round_float(self, value: Any, ndigits: int = 4) -> Any:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return value

        if math.isnan(value) or math.isinf(value):
            return None

        return round(value, ndigits)

    def _normalize_fitzpatrick_type(
        self,
        fitzpatrick_skin_type: Optional[Union[str, FitzpatrickSkinType]],
    ) -> FitzpatrickSkinType:
        if isinstance(fitzpatrick_skin_type, FitzpatrickSkinType):
            return fitzpatrick_skin_type

        if fitzpatrick_skin_type is None:
            return FitzpatrickSkinType.UNKNOWN

        value = str(fitzpatrick_skin_type).strip().upper()

        aliases = {
            "1": FitzpatrickSkinType.TYPE_1,
            "I": FitzpatrickSkinType.TYPE_1,
            "TYPE_1": FitzpatrickSkinType.TYPE_1,
            "2": FitzpatrickSkinType.TYPE_2,
            "II": FitzpatrickSkinType.TYPE_2,
            "TYPE_2": FitzpatrickSkinType.TYPE_2,
            "3": FitzpatrickSkinType.TYPE_3,
            "III": FitzpatrickSkinType.TYPE_3,
            "TYPE_3": FitzpatrickSkinType.TYPE_3,
            "4": FitzpatrickSkinType.TYPE_4,
            "IV": FitzpatrickSkinType.TYPE_4,
            "TYPE_4": FitzpatrickSkinType.TYPE_4,
            "5": FitzpatrickSkinType.TYPE_5,
            "V": FitzpatrickSkinType.TYPE_5,
            "TYPE_5": FitzpatrickSkinType.TYPE_5,
            "6": FitzpatrickSkinType.TYPE_6,
            "VI": FitzpatrickSkinType.TYPE_6,
            "TYPE_6": FitzpatrickSkinType.TYPE_6,
            "UNKNOWN": FitzpatrickSkinType.UNKNOWN,
        }

        return aliases.get(value, FitzpatrickSkinType.UNKNOWN)

    def _image_to_base64_jpeg(self, image_bgr: ImageArray) -> str:
        encode_params = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(self.config.heatmap_jpeg_quality),
        ]
        success, encoded = cv2.imencode(".jpg", image_bgr, encode_params)
        if not success:
            raise RuntimeError("Failed to encode image as JPEG")

        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    # -------------------------------------------------------------------------
    # JSON serialization
    # -------------------------------------------------------------------------

    def _region_dataclass_to_json(self, region: RegionUVIndicators) -> JSONDict:
        return {
            "region": region.region,
            "score_0_100": self._round_float(region.score_0_100),
            "pigmentation_score_0_100": self._round_float(region.pigmentation_score_0_100),
            "texture_score_0_100": self._round_float(region.texture_score_0_100),
            "dullness_score_0_100": self._round_float(region.dullness_score_0_100),
            "uneven_tone_score_0_100": self._round_float(region.uneven_tone_score_0_100),
            "affected_area_percent": self._round_float(region.affected_area_percent),
            "confidence": self._round_float(region.confidence),
            "contributing_factors": list(region.contributing_factors),
        }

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

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return None
            return value

        return value


# -----------------------------------------------------------------------------
# Example usage
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    demo_image = np.zeros((512, 512, 3), dtype=np.uint8)
    demo_image[:] = (120, 105, 90)

    analyzer = UVDamageAnalyzer()

    result = analyzer.analyze(
        image=demo_image,
        fitzpatrick_skin_type="IV",
        lifestyle_metadata={
            "sunscreen_use": "sometimes",
            "outdoor_exposure": "moderate",
            "location_uv_index": 8,
            "outdoor_exposure_minutes": 90,
            "sunscreen_reapplied": False,
        },
        return_visual_maps=True,
        request_id="demo_uv_analysis",
    )

    print(result)
