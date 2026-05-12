"""
pigmentation_pipeline.py
========================

High-level pigmentation analysis pipeline for AI dermatology platform.

Integrates:
- pigmentation_detector.py
- melasma_detector.py
- pih_detector.py
- uv_damage_analysis.py

Important:
- This module does NOT provide medical diagnosis.
- All outputs are labelled as AI-estimated visual indicators.
- Designed for FastAPI JSON-safe responses.
- Supports Indian and darker skin tones through dynamic normalization and
  detector-level skin-tone-aware analysis.

Author: AI Dermatology Platform
"""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, Union

import cv2
import numpy as np


# ---------------------------------------------------------------------
# Local modular imports
# ---------------------------------------------------------------------
try:
    from .pigmentation_detector import PigmentationDetector
except ImportError:
    from pigmentation_detector import PigmentationDetector

try:
    from .melasma_detector import MelasmaDetector
except ImportError:
    from melasma_detector import MelasmaDetector

try:
    from .pih_detector import PIHDetector
except ImportError:
    from pih_detector import PIHDetector

try:
    from .uv_damage_analysis import UVDamageAnalyzer
except ImportError:
    from uv_damage_analysis import UVDamageAnalyzer


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# ---------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------
JSONDict = Dict[str, Any]
MaskDict = Mapping[str, np.ndarray]


class AnalyzerProtocol(Protocol):
    def analyze(self, *args: Any, **kwargs: Any) -> JSONDict:
        ...


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class PigmentationPipelineConfig:
    """
    Configuration for PigmentationAnalysisPipeline.
    """

    enable_general_pigmentation: bool = True
    enable_melasma_analysis: bool = True
    enable_pih_analysis: bool = True
    enable_uv_damage_analysis: bool = True

    enable_unified_heatmap: bool = True
    enable_overlay_metadata: bool = True

    min_skin_area_percent: float = 5.0
    max_image_dimension: int = 1600

    heatmap_alpha: float = 0.45

    confidence_floor: float = 0.05
    confidence_ceiling: float = 0.98

    fail_fast: bool = False
    include_debug_metadata: bool = False

    label_prefix: str = "AI-estimated visual indicators"

    # Future extensibility hooks
    enable_foundation_model_hooks: bool = False
    enable_sam2_refinement_hook: bool = False
    enable_longitudinal_tracking_hook: bool = False


# ---------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------
def _now_ms() -> int:
    return int(time.time() * 1000)


def _json_safe(value: Any) -> Any:
    """
    Convert NumPy / OpenCV values into JSON-safe Python values.
    """
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value

    return value


def _clip_score(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
        if np.isnan(score) or np.isinf(score):
            return default
        return float(np.clip(score, 0.0, 100.0))
    except Exception:
        return default


def _clip_confidence(value: Any, floor: float = 0.0, ceiling: float = 1.0) -> float:
    try:
        confidence = float(value)
        if np.isnan(confidence) or np.isinf(confidence):
            return floor
        return float(np.clip(confidence, floor, ceiling))
    except Exception:
        return floor


def _safe_percent(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return float(np.clip((numerator / denominator) * 100.0, 0.0, 100.0))


def _validate_image(image: np.ndarray) -> None:
    if image is None:
        raise ValueError("Input image cannot be None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input image must be a NumPy array / OpenCV image.")

    if image.ndim not in (2, 3):
        raise ValueError("Input image must be grayscale or BGR/RGB image.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("Input image must have 3 or 4 channels.")


def _normalize_image(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """
    Normalize image to BGR uint8 and resize if extremely large.

    Returns:
        normalized_image, scale_factor
    """
    _validate_image(image)

    img = image.copy()

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    h, w = img.shape[:2]
    longest = max(h, w)

    if longest <= max_dim:
        return img, 1.0

    scale = max_dim / float(longest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _resize_mask(mask: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw

    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)

    if not isinstance(mask, np.ndarray):
        raise TypeError("Mask must be a NumPy array.")

    if mask.ndim == 3:
        mask = mask[..., 0]

    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    return (mask > 0).astype(np.uint8) * 255


def _prepare_optional_mask(mask: Optional[np.ndarray], image_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    return _resize_mask(mask, image_shape)


def _prepare_region_masks(
    facial_region_masks: Optional[Mapping[str, np.ndarray]],
    image_shape: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    if not facial_region_masks:
        return {}

    prepared: Dict[str, np.ndarray] = {}

    for region_name, region_mask in facial_region_masks.items():
        if region_mask is None:
            continue

        try:
            prepared[str(region_name)] = _resize_mask(region_mask, image_shape)
        except Exception as exc:
            logger.warning(
                "Skipping invalid facial region mask.",
                extra={"region": region_name, "error": str(exc)},
            )

    return prepared


def _extract_mask_from_report(report: Mapping[str, Any], candidate_keys: List[str]) -> Optional[np.ndarray]:
    for key in candidate_keys:
        value = report.get(key)
        if isinstance(value, np.ndarray):
            return value

    masks = report.get("masks")
    if isinstance(masks, Mapping):
        for key in candidate_keys:
            value = masks.get(key)
            if isinstance(value, np.ndarray):
                return value

    return None


def _extract_heatmap_from_report(report: Mapping[str, Any], candidate_keys: List[str]) -> Optional[np.ndarray]:
    for key in candidate_keys:
        value = report.get(key)
        if isinstance(value, np.ndarray):
            return value

    heatmaps = report.get("heatmaps")
    if isinstance(heatmaps, Mapping):
        for key in candidate_keys:
            value = heatmaps.get(key)
            if isinstance(value, np.ndarray):
                return value

    return None


def _extract_score(report: Mapping[str, Any], keys: List[str], default: float = 0.0) -> float:
    for key in keys:
        if key in report:
            return _clip_score(report.get(key), default=default)
    return default


def _extract_confidence(report: Mapping[str, Any], default: float = 0.5) -> float:
    possible_keys = [
        "confidence",
        "confidence_score",
        "overall_confidence",
        "analysis_confidence",
    ]

    for key in possible_keys:
        if key in report:
            return _clip_confidence(report.get(key), 0.0, 1.0)

    return default


def _extract_region_scores(report: Mapping[str, Any]) -> Dict[str, float]:
    candidates = [
        "region_scores",
        "region_wise_scores",
        "region_wise_pigmentation_score",
        "region_wise_pih_density",
        "region_wise_melasma_likelihood",
        "region_wise_uv_damage_score",
        "region_metrics",
    ]

    for key in candidates:
        value = report.get(key)
        if isinstance(value, Mapping):
            extracted: Dict[str, float] = {}

            for region, metric in value.items():
                if isinstance(metric, Mapping):
                    score = (
                        metric.get("score")
                        or metric.get("severity")
                        or metric.get("likelihood")
                        or metric.get("density")
                        or metric.get("affected_area_percent")
                        or 0.0
                    )
                    extracted[str(region)] = _clip_score(score)
                else:
                    extracted[str(region)] = _clip_score(metric)

            return extracted

    return {}


def _region_affected_percent(mask: np.ndarray, region_mask: np.ndarray) -> float:
    region_binary = region_mask > 0
    if np.count_nonzero(region_binary) == 0:
        return 0.0

    affected = np.logical_and(mask > 0, region_binary)
    return _safe_percent(float(np.count_nonzero(affected)), float(np.count_nonzero(region_binary)))


def _build_default_skin_mask(image: np.ndarray) -> np.ndarray:
    """
    Conservative fallback skin-like mask.

    This is not a clinical segmentation model. It is only used when upstream
    skin segmentation is unavailable.
    """
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    y, cr, cb = cv2.split(ycrcb)
    h, s, v = cv2.split(hsv)

    # Broad skin range to avoid excluding Indian and darker skin tones.
    mask_ycrcb = cv2.inRange(ycrcb, np.array([20, 125, 75]), np.array([255, 180, 145]))

    # Low-confidence fallback range in HSV.
    mask_hsv = cv2.inRange(hsv, np.array([0, 10, 20]), np.array([35, 255, 255]))

    mask = cv2.bitwise_or(mask_ycrcb, mask_hsv)

    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return (mask > 0).astype(np.uint8) * 255


def _estimate_lighting_quality(image: np.ndarray, skin_mask: Optional[np.ndarray]) -> JSONDict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if skin_mask is not None and np.count_nonzero(skin_mask) > 0:
        pixels = gray[skin_mask > 0]
    else:
        pixels = gray.reshape(-1)

    mean_luma = float(np.mean(pixels)) if pixels.size else 0.0
    std_luma = float(np.std(pixels)) if pixels.size else 0.0

    underexposed = mean_luma < 45
    overexposed = mean_luma > 220
    low_contrast = std_luma < 18

    quality_score = 100.0

    if underexposed:
        quality_score -= 30.0
    if overexposed:
        quality_score -= 30.0
    if low_contrast:
        quality_score -= 20.0

    quality_score = _clip_score(quality_score)

    return {
        "mean_luminance": round(mean_luma, 3),
        "luminance_std": round(std_luma, 3),
        "underexposed": bool(underexposed),
        "overexposed": bool(overexposed),
        "low_contrast": bool(low_contrast),
        "lighting_quality_score_0_100": quality_score,
    }


def _normalize_heatmap(heatmap: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw

    if heatmap.ndim == 3:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)

    if heatmap.shape[:2] != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    heatmap = heatmap.astype(np.float32)

    min_val = float(np.min(heatmap))
    max_val = float(np.max(heatmap))

    if max_val - min_val < 1e-6:
        return np.zeros((h, w), dtype=np.uint8)

    normalized = ((heatmap - min_val) / (max_val - min_val)) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def _mask_to_heatmap(mask: Optional[np.ndarray], shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw

    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)

    mask = _resize_mask(mask, shape_hw)
    blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=13, sigmaY=13)
    return _normalize_heatmap(blurred, shape_hw)


def _weighted_average_score(items: List[Tuple[float, float]]) -> float:
    total_weight = sum(max(weight, 0.0) for _, weight in items)

    if total_weight <= 0:
        return 0.0

    value = sum(_clip_score(score) * max(weight, 0.0) for score, weight in items) / total_weight
    return _clip_score(value)


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
class PigmentationAnalysisPipeline:
    """
    Full pigmentation analysis pipeline.

    Input:
        OpenCV / NumPy image.

    Optional context:
        - skin mask
        - facial region masks
        - acne detections
        - Fitzpatrick skin type
        - wrinkle/fine-line report
        - lifestyle metadata

    Output:
        JSON-safe report with scores, region intelligence, explanations,
        and overlay/heatmap metadata.
    """

    def __init__(
        self,
        config: Optional[PigmentationPipelineConfig] = None,
        pigmentation_detector: Optional[AnalyzerProtocol] = None,
        melasma_detector: Optional[AnalyzerProtocol] = None,
        pih_detector: Optional[AnalyzerProtocol] = None,
        uv_damage_analyzer: Optional[AnalyzerProtocol] = None,
    ) -> None:
        self.config = config or PigmentationPipelineConfig()

        self.pigmentation_detector = pigmentation_detector or PigmentationDetector()
        self.melasma_detector = melasma_detector or MelasmaDetector()
        self.pih_detector = pih_detector or PIHDetector()
        self.uv_damage_analyzer = uv_damage_analyzer or UVDamageAnalyzer()

        logger.info(
            "PigmentationAnalysisPipeline initialized.",
            extra={
                "general_enabled": self.config.enable_general_pigmentation,
                "melasma_enabled": self.config.enable_melasma_analysis,
                "pih_enabled": self.config.enable_pih_analysis,
                "uv_enabled": self.config.enable_uv_damage_analysis,
            },
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------
    def analyze(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray] = None,
        facial_region_masks: Optional[Mapping[str, np.ndarray]] = None,
        acne_detections: Optional[List[Mapping[str, Any]]] = None,
        fitzpatrick_skin_type: Optional[Union[int, str]] = None,
        wrinkle_fine_line_report: Optional[Mapping[str, Any]] = None,
        lifestyle_metadata: Optional[Mapping[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> JSONDict:
        """
        Run full pigmentation analysis.

        Returns:
            JSON-safe pigmentation report.
        """
        started = time.time()
        request_id = request_id or f"pigmentation-{_now_ms()}"

        try:
            normalized_image, scale_factor = _normalize_image(
                image=image,
                max_dim=self.config.max_image_dimension,
            )

            h, w = normalized_image.shape[:2]
            image_shape = (h, w)

            prepared_skin_mask = _prepare_optional_mask(skin_mask, image_shape)

            if prepared_skin_mask is None:
                prepared_skin_mask = _build_default_skin_mask(normalized_image)
                skin_mask_source = "fallback_skin_like_mask"
            else:
                skin_mask_source = "provided_skin_mask"

            prepared_region_masks = _prepare_region_masks(facial_region_masks, image_shape)

            skin_area_percent = _safe_percent(
                float(np.count_nonzero(prepared_skin_mask)),
                float(h * w),
            )

            lighting_quality = _estimate_lighting_quality(normalized_image, prepared_skin_mask)

            if skin_area_percent < self.config.min_skin_area_percent:
                logger.warning(
                    "Low skin-mask coverage detected.",
                    extra={
                        "request_id": request_id,
                        "skin_area_percent": skin_area_percent,
                    },
                )

            context = {
                "request_id": request_id,
                "fitzpatrick_skin_type": fitzpatrick_skin_type,
                "lighting_quality": lighting_quality,
                "skin_mask_source": skin_mask_source,
                "skin_area_percent": skin_area_percent,
                "image_shape": [h, w],
                "scale_factor": scale_factor,
                "label": self.config.label_prefix,
            }

            general_report = self._run_general_pigmentation(
                image=normalized_image,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
                lighting_quality_metadata=lighting_quality,
                request_id=request_id,
            )

            pigmentation_mask = _extract_mask_from_report(
                general_report,
                [
                    "pigmentation_mask",
                    "hyperpigmentation_mask",
                    "combined_pigmentation_mask",
                    "mask",
                ],
            )

            melasma_report = self._run_melasma(
                image=normalized_image,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
                pigmentation_mask=pigmentation_mask,
                request_id=request_id,
            )

            pih_report = self._run_pih(
                image=normalized_image,
                acne_detections=acne_detections or [],
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
                pigmentation_mask=pigmentation_mask,
                request_id=request_id,
            )

            uv_report = self._run_uv_damage(
                image=normalized_image,
                skin_mask=prepared_skin_mask,
                facial_region_masks=prepared_region_masks,
                fitzpatrick_skin_type=fitzpatrick_skin_type,
                wrinkle_fine_line_report=wrinkle_fine_line_report or {},
                lifestyle_metadata=lifestyle_metadata or {},
                pigmentation_report=general_report,
                request_id=request_id,
            )

            unified_masks = self._generate_unified_masks(
                image_shape=image_shape,
                general_report=general_report,
                melasma_report=melasma_report,
                pih_report=pih_report,
                uv_report=uv_report,
                skin_mask=prepared_skin_mask,
            )

            unified_heatmaps = self._generate_unified_heatmaps(
                image=normalized_image,
                image_shape=image_shape,
                reports={
                    "general_pigmentation": general_report,
                    "melasma": melasma_report,
                    "pih": pih_report,
                    "uv_damage": uv_report,
                },
                unified_masks=unified_masks,
            )

            merged_scores = self._merge_scores(
                general_report=general_report,
                melasma_report=melasma_report,
                pih_report=pih_report,
                uv_report=uv_report,
                unified_masks=unified_masks,
                skin_mask=prepared_skin_mask,
            )

            region_scores = self._merge_region_scores(
                facial_region_masks=prepared_region_masks,
                unified_mask=unified_masks["combined_pigmentation_indicator_mask"],
                reports={
                    "general_pigmentation": general_report,
                    "melasma": melasma_report,
                    "pih": pih_report,
                    "uv_damage": uv_report,
                },
            )

            confidence = self._calculate_pipeline_confidence(
                reports=[
                    general_report,
                    melasma_report,
                    pih_report,
                    uv_report,
                ],
                lighting_quality=lighting_quality,
                skin_area_percent=skin_area_percent,
            )

            explanation = self._build_explanation(
                merged_scores=merged_scores,
                confidence=confidence,
                region_scores=region_scores,
                skin_area_percent=skin_area_percent,
                lighting_quality=lighting_quality,
                acne_detections=acne_detections or [],
                lifestyle_metadata=lifestyle_metadata or {},
            )

            next_best_analysis = self._suggest_next_best_analysis(
                merged_scores=merged_scores,
                confidence=confidence,
                acne_detections=acne_detections or [],
                wrinkle_fine_line_report=wrinkle_fine_line_report or {},
                lifestyle_metadata=lifestyle_metadata or {},
            )

            elapsed_ms = round((time.time() - started) * 1000.0, 3)

            report: JSONDict = {
                "request_id": request_id,
                "analysis_type": "pigmentation_analysis",
                "label": self.config.label_prefix,
                "medical_disclaimer": (
                    "This report describes AI-estimated visual indicators from an image. "
                    "It is not a medical diagnosis."
                ),
                "pigmentation_score_0_100": merged_scores["pigmentation_score_0_100"],
                "melasma_likelihood_0_100": merged_scores["melasma_likelihood_0_100"],
                "pih_likelihood_0_100": merged_scores["pih_likelihood_0_100"],
                "uv_damage_score_0_100": merged_scores["uv_damage_score_0_100"],
                "affected_area_percent": merged_scores["affected_area_percent"],
                "confidence": confidence,
                "region_scores": region_scores,
                "explanation": explanation,
                "next_best_analysis": next_best_analysis,
                "overlays": self._build_overlay_metadata(
                    image_shape=image_shape,
                    unified_masks=unified_masks,
                    unified_heatmaps=unified_heatmaps,
                ),
                "module_reports": {
                    "general_pigmentation": self._strip_arrays(general_report),
                    "melasma": self._strip_arrays(melasma_report),
                    "pih": self._strip_arrays(pih_report),
                    "uv_damage": self._strip_arrays(uv_report),
                },
                "context": _json_safe(context),
                "processing": {
                    "elapsed_ms": elapsed_ms,
                    "image_resized": bool(scale_factor != 1.0),
                    "scale_factor": float(scale_factor),
                    "pipeline_version": "1.0.0",
                },
                "future_hooks": self._build_future_hooks_metadata(),
            }

            if self.config.include_debug_metadata:
                report["debug"] = {
                    "skin_mask_source": skin_mask_source,
                    "skin_area_percent": skin_area_percent,
                    "lighting_quality": lighting_quality,
                    "enabled_modules": {
                        "general_pigmentation": self.config.enable_general_pigmentation,
                        "melasma": self.config.enable_melasma_analysis,
                        "pih": self.config.enable_pih_analysis,
                        "uv_damage": self.config.enable_uv_damage_analysis,
                    },
                }

            return _json_safe(report)

        except Exception as exc:
            logger.exception(
                "Pigmentation analysis pipeline failed.",
                extra={"request_id": request_id, "error": str(exc)},
            )

            if self.config.fail_fast:
                raise

            return {
                "request_id": request_id,
                "analysis_type": "pigmentation_analysis",
                "label": self.config.label_prefix,
                "success": False,
                "error": {
                    "message": str(exc),
                    "type": exc.__class__.__name__,
                },
                "medical_disclaimer": (
                    "This report describes AI-estimated visual indicators from an image. "
                    "It is not a medical diagnosis."
                ),
                "pigmentation_score_0_100": 0.0,
                "melasma_likelihood_0_100": 0.0,
                "pih_likelihood_0_100": 0.0,
                "uv_damage_score_0_100": 0.0,
                "region_scores": {},
                "affected_area_percent": 0.0,
                "confidence": 0.0,
                "explanation": "Pigmentation analysis could not be completed for this image.",
                "overlays": {},
                "next_best_analysis": [
                    "Retry with a clear, front-facing image in even lighting.",
                    "Ensure the face or skin region is visible and not heavily shadowed.",
                ],
                "processing": {
                    "elapsed_ms": round((time.time() - started) * 1000.0, 3),
                    "pipeline_version": "1.0.0",
                },
                "debug_traceback": traceback.format_exc() if self.config.include_debug_metadata else None,
            }

    # -----------------------------------------------------------------
    # Module runners
    # -----------------------------------------------------------------
    def _run_general_pigmentation(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray],
        facial_region_masks: Mapping[str, np.ndarray],
        fitzpatrick_skin_type: Optional[Union[int, str]],
        lighting_quality_metadata: Mapping[str, Any],
        request_id: str,
    ) -> JSONDict:
        if not self.config.enable_general_pigmentation:
            return self._disabled_report("general_pigmentation")

        kwargs = {
            "image": image,
            "skin_mask": skin_mask,
            "facial_region_masks": facial_region_masks,
            "fitzpatrick_skin_type": fitzpatrick_skin_type,
            "lighting_quality_metadata": lighting_quality_metadata,
            "request_id": request_id,
        }

        return self._safe_analyze(
            analyzer=self.pigmentation_detector,
            module_name="general_pigmentation",
            kwargs=kwargs,
        )

    def _run_melasma(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray],
        facial_region_masks: Mapping[str, np.ndarray],
        fitzpatrick_skin_type: Optional[Union[int, str]],
        pigmentation_mask: Optional[np.ndarray],
        request_id: str,
    ) -> JSONDict:
        if not self.config.enable_melasma_analysis:
            return self._disabled_report("melasma")

        kwargs = {
            "image": image,
            "skin_mask": skin_mask,
            "facial_region_masks": facial_region_masks,
            "fitzpatrick_skin_type": fitzpatrick_skin_type,
            "pigmentation_mask": pigmentation_mask,
            "request_id": request_id,
        }

        return self._safe_analyze(
            analyzer=self.melasma_detector,
            module_name="melasma",
            kwargs=kwargs,
        )

    def _run_pih(
        self,
        image: np.ndarray,
        acne_detections: List[Mapping[str, Any]],
        skin_mask: Optional[np.ndarray],
        facial_region_masks: Mapping[str, np.ndarray],
        fitzpatrick_skin_type: Optional[Union[int, str]],
        pigmentation_mask: Optional[np.ndarray],
        request_id: str,
    ) -> JSONDict:
        if not self.config.enable_pih_analysis:
            return self._disabled_report("pih")

        kwargs = {
            "image": image,
            "acne_detections": acne_detections,
            "skin_mask": skin_mask,
            "facial_region_masks": facial_region_masks,
            "fitzpatrick_skin_type": fitzpatrick_skin_type,
            "pigmentation_mask": pigmentation_mask,
            "request_id": request_id,
        }

        return self._safe_analyze(
            analyzer=self.pih_detector,
            module_name="pih",
            kwargs=kwargs,
        )

    def _run_uv_damage(
        self,
        image: np.ndarray,
        skin_mask: Optional[np.ndarray],
        facial_region_masks: Mapping[str, np.ndarray],
        fitzpatrick_skin_type: Optional[Union[int, str]],
        wrinkle_fine_line_report: Mapping[str, Any],
        lifestyle_metadata: Mapping[str, Any],
        pigmentation_report: Mapping[str, Any],
        request_id: str,
    ) -> JSONDict:
        if not self.config.enable_uv_damage_analysis:
            return self._disabled_report("uv_damage")

        kwargs = {
            "image": image,
            "skin_mask": skin_mask,
            "facial_region_masks": facial_region_masks,
            "fitzpatrick_skin_type": fitzpatrick_skin_type,
            "wrinkle_fine_line_report": wrinkle_fine_line_report,
            "lifestyle_metadata": lifestyle_metadata,
            "pigmentation_report": pigmentation_report,
            "request_id": request_id,
        }

        return self._safe_analyze(
            analyzer=self.uv_damage_analyzer,
            module_name="uv_damage",
            kwargs=kwargs,
        )

    def _safe_analyze(
        self,
        analyzer: AnalyzerProtocol,
        module_name: str,
        kwargs: Mapping[str, Any],
    ) -> JSONDict:
        """
        Calls analyzer.analyze while tolerating different method signatures.

        This lets your individual detector files evolve independently.
        """
        try:
            if hasattr(analyzer, "analyze"):
                try:
                    result = analyzer.analyze(**kwargs)
                except TypeError:
                    # Fallback for detectors with simpler signatures.
                    result = analyzer.analyze(kwargs["image"])

            elif hasattr(analyzer, "detect"):
                try:
                    result = analyzer.detect(**kwargs)
                except TypeError:
                    result = analyzer.detect(kwargs["image"])
            else:
                raise AttributeError(
                    f"{module_name} analyzer must expose analyze() or detect()."
                )

            if not isinstance(result, dict):
                raise TypeError(f"{module_name} returned non-dict result.")

            result.setdefault("module_name", module_name)
            result.setdefault("success", True)
            result.setdefault("label", self.config.label_prefix)

            return result

        except Exception as exc:
            logger.exception(
                "Pigmentation submodule failed.",
                extra={"module": module_name, "error": str(exc)},
            )

            if self.config.fail_fast:
                raise

            return {
                "module_name": module_name,
                "success": False,
                "label": self.config.label_prefix,
                "error": {
                    "message": str(exc),
                    "type": exc.__class__.__name__,
                },
                "confidence": 0.0,
                "score": 0.0,
                "explanation": f"{module_name} analysis could not be completed.",
            }

    @staticmethod
    def _disabled_report(module_name: str) -> JSONDict:
        return {
            "module_name": module_name,
            "success": False,
            "disabled": True,
            "confidence": 0.0,
            "score": 0.0,
            "explanation": f"{module_name} analysis is disabled.",
        }

    # -----------------------------------------------------------------
    # Fusion logic
    # -----------------------------------------------------------------
    def _generate_unified_masks(
        self,
        image_shape: Tuple[int, int],
        general_report: Mapping[str, Any],
        melasma_report: Mapping[str, Any],
        pih_report: Mapping[str, Any],
        uv_report: Mapping[str, Any],
        skin_mask: Optional[np.ndarray],
    ) -> Dict[str, np.ndarray]:
        general_mask = _extract_mask_from_report(
            general_report,
            [
                "pigmentation_mask",
                "hyperpigmentation_mask",
                "combined_pigmentation_mask",
                "mask",
            ],
        )

        melasma_mask = _extract_mask_from_report(
            melasma_report,
            [
                "melasma_candidate_mask",
                "melasma_mask",
                "candidate_mask",
                "mask",
            ],
        )

        pih_mask = _extract_mask_from_report(
            pih_report,
            [
                "pih_mask",
                "pih_candidate_mask",
                "candidate_mask",
                "mask",
            ],
        )

        uv_mask = _extract_mask_from_report(
            uv_report,
            [
                "uv_damage_mask",
                "uv_indicator_mask",
                "photoaging_indicator_mask",
                "mask",
            ],
        )

        masks = {
            "general_pigmentation_mask": _resize_mask(general_mask, image_shape)
            if general_mask is not None
            else np.zeros(image_shape, dtype=np.uint8),
            "melasma_candidate_mask": _resize_mask(melasma_mask, image_shape)
            if melasma_mask is not None
            else np.zeros(image_shape, dtype=np.uint8),
            "pih_candidate_mask": _resize_mask(pih_mask, image_shape)
            if pih_mask is not None
            else np.zeros(image_shape, dtype=np.uint8),
            "uv_damage_indicator_mask": _resize_mask(uv_mask, image_shape)
            if uv_mask is not None
            else np.zeros(image_shape, dtype=np.uint8),
        }

        combined = np.zeros(image_shape, dtype=np.uint8)

        for mask in masks.values():
            combined = cv2.bitwise_or(combined, mask)

        if skin_mask is not None:
            combined = cv2.bitwise_and(combined, _resize_mask(skin_mask, image_shape))

        kernel = np.ones((3, 3), dtype=np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=1)

        masks["combined_pigmentation_indicator_mask"] = combined

        return masks

    def _generate_unified_heatmaps(
        self,
        image: np.ndarray,
        image_shape: Tuple[int, int],
        reports: Mapping[str, Mapping[str, Any]],
        unified_masks: Mapping[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        h, w = image_shape

        if not self.config.enable_unified_heatmap:
            empty = np.zeros((h, w), dtype=np.uint8)
            return {
                "combined_heatmap": empty,
                "general_pigmentation_heatmap": empty,
                "melasma_heatmap": empty,
                "pih_heatmap": empty,
                "uv_damage_heatmap": empty,
            }

        heatmaps: Dict[str, np.ndarray] = {}

        heatmaps["general_pigmentation_heatmap"] = self._report_heatmap_or_mask(
            report=reports["general_pigmentation"],
            mask=unified_masks["general_pigmentation_mask"],
            shape_hw=image_shape,
            candidate_keys=[
                "severity_heatmap",
                "pigmentation_heatmap",
                "heatmap",
            ],
        )

        heatmaps["melasma_heatmap"] = self._report_heatmap_or_mask(
            report=reports["melasma"],
            mask=unified_masks["melasma_candidate_mask"],
            shape_hw=image_shape,
            candidate_keys=[
                "melasma_heatmap",
                "candidate_heatmap",
                "heatmap",
            ],
        )

        heatmaps["pih_heatmap"] = self._report_heatmap_or_mask(
            report=reports["pih"],
            mask=unified_masks["pih_candidate_mask"],
            shape_hw=image_shape,
            candidate_keys=[
                "pih_heatmap",
                "candidate_heatmap",
                "heatmap",
            ],
        )

        heatmaps["uv_damage_heatmap"] = self._report_heatmap_or_mask(
            report=reports["uv_damage"],
            mask=unified_masks["uv_damage_indicator_mask"],
            shape_hw=image_shape,
            candidate_keys=[
                "uv_damage_heatmap",
                "uv_indicator_heatmap",
                "photoaging_heatmap",
                "heatmap",
            ],
        )

        combined_float = np.zeros((h, w), dtype=np.float32)

        weights = {
            "general_pigmentation_heatmap": 0.40,
            "melasma_heatmap": 0.20,
            "pih_heatmap": 0.25,
            "uv_damage_heatmap": 0.15,
        }

        for name, weight in weights.items():
            combined_float += heatmaps[name].astype(np.float32) * weight

        combined_heatmap = np.clip(combined_float, 0, 255).astype(np.uint8)
        heatmaps["combined_heatmap"] = combined_heatmap

        return heatmaps

    def _report_heatmap_or_mask(
        self,
        report: Mapping[str, Any],
        mask: np.ndarray,
        shape_hw: Tuple[int, int],
        candidate_keys: List[str],
    ) -> np.ndarray:
        heatmap = _extract_heatmap_from_report(report, candidate_keys)

        if heatmap is not None:
            return _normalize_heatmap(heatmap, shape_hw)

        return _mask_to_heatmap(mask, shape_hw)

    def _merge_scores(
        self,
        general_report: Mapping[str, Any],
        melasma_report: Mapping[str, Any],
        pih_report: Mapping[str, Any],
        uv_report: Mapping[str, Any],
        unified_masks: Mapping[str, np.ndarray],
        skin_mask: Optional[np.ndarray],
    ) -> JSONDict:
        general_score = _extract_score(
            general_report,
            [
                "pigmentation_score_0_100",
                "pigmentation_score",
                "overall_score",
                "severity_score",
                "score",
            ],
            default=0.0,
        )

        melasma_likelihood = _extract_score(
            melasma_report,
            [
                "melasma_likelihood_0_100",
                "melasma_likelihood",
                "likelihood_score",
                "confidence_score_0_100",
                "score",
            ],
            default=0.0,
        )

        pih_likelihood = _extract_score(
            pih_report,
            [
                "pih_likelihood_0_100",
                "pih_likelihood",
                "acne_to_pih_association_score",
                "severity_score",
                "score",
            ],
            default=0.0,
        )

        uv_damage_score = _extract_score(
            uv_report,
            [
                "uv_damage_score_0_100",
                "uv_damage_score",
                "photoaging_score",
                "score",
            ],
            default=0.0,
        )

        combined_mask = unified_masks["combined_pigmentation_indicator_mask"]

        if skin_mask is not None and np.count_nonzero(skin_mask) > 0:
            denominator = float(np.count_nonzero(skin_mask))
        else:
            denominator = float(combined_mask.shape[0] * combined_mask.shape[1])

        affected_area_percent = _safe_percent(
            float(np.count_nonzero(combined_mask)),
            denominator,
        )

        fused_pigmentation_score = _weighted_average_score(
            [
                (general_score, 0.50),
                (affected_area_percent, 0.20),
                (melasma_likelihood, 0.10),
                (pih_likelihood, 0.10),
                (uv_damage_score, 0.10),
            ]
        )

        return {
            "pigmentation_score_0_100": round(fused_pigmentation_score, 3),
            "melasma_likelihood_0_100": round(melasma_likelihood, 3),
            "pih_likelihood_0_100": round(pih_likelihood, 3),
            "uv_damage_score_0_100": round(uv_damage_score, 3),
            "affected_area_percent": round(affected_area_percent, 3),
        }

    def _merge_region_scores(
        self,
        facial_region_masks: Mapping[str, np.ndarray],
        unified_mask: np.ndarray,
        reports: Mapping[str, Mapping[str, Any]],
    ) -> JSONDict:
        region_names = set(facial_region_masks.keys())

        extracted_by_module = {
            module_name: _extract_region_scores(report)
            for module_name, report in reports.items()
        }

        for module_scores in extracted_by_module.values():
            region_names.update(module_scores.keys())

        region_scores: JSONDict = {}

        for region in sorted(region_names):
            module_values: Dict[str, float] = {}

            for module_name, module_scores in extracted_by_module.items():
                if region in module_scores:
                    module_values[module_name] = _clip_score(module_scores[region])

            affected_percent = 0.0

            if region in facial_region_masks:
                affected_percent = _region_affected_percent(
                    mask=unified_mask,
                    region_mask=facial_region_masks[region],
                )

            composite = _weighted_average_score(
                [
                    (module_values.get("general_pigmentation", 0.0), 0.45),
                    (module_values.get("melasma", 0.0), 0.20),
                    (module_values.get("pih", 0.0), 0.20),
                    (module_values.get("uv_damage", 0.0), 0.15),
                    (affected_percent, 0.25),
                ]
            )

            region_scores[region] = {
                "pigmentation_indicator_score_0_100": round(composite, 3),
                "affected_area_percent": round(affected_percent, 3),
                "module_scores": {
                    key: round(value, 3) for key, value in module_values.items()
                },
            }

        if not region_scores:
            region_scores["overall_visible_skin"] = {
                "pigmentation_indicator_score_0_100": 0.0,
                "affected_area_percent": 0.0,
                "module_scores": {},
            }

        return region_scores

    def _calculate_pipeline_confidence(
        self,
        reports: List[Mapping[str, Any]],
        lighting_quality: Mapping[str, Any],
        skin_area_percent: float,
    ) -> float:
        module_confidences = []

        for report in reports:
            if report.get("success", False):
                module_confidences.append(_extract_confidence(report, default=0.5))

        if module_confidences:
            base_confidence = float(np.mean(module_confidences))
        else:
            base_confidence = 0.1

        lighting_score = _clip_score(
            lighting_quality.get("lighting_quality_score_0_100", 70.0)
        ) / 100.0

        skin_area_factor = np.clip(skin_area_percent / 25.0, 0.25, 1.0)

        confidence = base_confidence * 0.70 + lighting_score * 0.20 + skin_area_factor * 0.10

        return round(
            _clip_confidence(
                confidence,
                self.config.confidence_floor,
                self.config.confidence_ceiling,
            ),
            4,
        )

    # -----------------------------------------------------------------
    # Output builders
    # -----------------------------------------------------------------
    def _build_explanation(
        self,
        merged_scores: Mapping[str, float],
        confidence: float,
        region_scores: Mapping[str, Any],
        skin_area_percent: float,
        lighting_quality: Mapping[str, Any],
        acne_detections: List[Mapping[str, Any]],
        lifestyle_metadata: Mapping[str, Any],
    ) -> str:
        pigmentation_score = merged_scores["pigmentation_score_0_100"]
        melasma_score = merged_scores["melasma_likelihood_0_100"]
        pih_score = merged_scores["pih_likelihood_0_100"]
        uv_score = merged_scores["uv_damage_score_0_100"]
        affected_area = merged_scores["affected_area_percent"]

        strongest_regions = sorted(
            region_scores.items(),
            key=lambda item: item[1].get("pigmentation_indicator_score_0_100", 0.0)
            if isinstance(item[1], Mapping)
            else 0.0,
            reverse=True,
        )[:3]

        region_text = ", ".join([region for region, _ in strongest_regions]) or "visible skin"

        notes: List[str] = []

        if lighting_quality.get("underexposed"):
            notes.append("image appears underexposed")
        if lighting_quality.get("overexposed"):
            notes.append("image appears overexposed")
        if lighting_quality.get("low_contrast"):
            notes.append("image has low contrast")
        if skin_area_percent < self.config.min_skin_area_percent:
            notes.append("visible skin area is limited")
        if acne_detections:
            notes.append("acne detections were considered for PIH-like mark association")
        if lifestyle_metadata:
            notes.append("available lifestyle metadata was considered for UV-related context")

        note_text = f" Additional quality/context notes: {', '.join(notes)}." if notes else ""

        return (
            f"{self.config.label_prefix}: The image shows an overall pigmentation "
            f"indicator score of {pigmentation_score:.1f}/100, with approximately "
            f"{affected_area:.1f}% of the visible skin area flagged by the unified "
            f"pigmentation mask. Melasma-like visual pattern likelihood is "
            f"{melasma_score:.1f}/100, PIH-like mark likelihood is {pih_score:.1f}/100, "
            f"and UV-damage-like visual indicator score is {uv_score:.1f}/100. "
            f"The most relevant regions are: {region_text}. "
            f"Pipeline confidence is {confidence:.2f}. "
            f"This is not a diagnosis and should be interpreted as image-based visual analysis only."
            f"{note_text}"
        )

    def _suggest_next_best_analysis(
        self,
        merged_scores: Mapping[str, float],
        confidence: float,
        acne_detections: List[Mapping[str, Any]],
        wrinkle_fine_line_report: Mapping[str, Any],
        lifestyle_metadata: Mapping[str, Any],
    ) -> List[str]:
        suggestions: List[str] = []

        if confidence < 0.45:
            suggestions.append(
                "Repeat image capture with bright, even lighting and a front-facing view."
            )

        if merged_scores["pih_likelihood_0_100"] >= 35 or acne_detections:
            suggestions.append(
                "Run acne analysis and compare acne lesion locations with PIH-like dark mark locations."
            )

        if merged_scores["melasma_likelihood_0_100"] >= 35:
            suggestions.append(
                "Run region-symmetry review for cheek, forehead, upper-lip, and nose-bridge pigmentation patterns."
            )

        if merged_scores["uv_damage_score_0_100"] >= 35:
            suggestions.append(
                "Run aging, fine-line, redness, and texture analysis to correlate UV-like visual indicators."
            )

        if not wrinkle_fine_line_report:
            suggestions.append(
                "Add wrinkle and fine-line report input for stronger UV-damage-like visual context."
            )

        if not lifestyle_metadata:
            suggestions.append(
                "Optionally add lifestyle metadata such as sun exposure pattern, sunscreen use, and outdoor activity frequency."
            )

        suggestions.append(
            "Use longitudinal tracking with the same lighting and camera distance to monitor visual changes over time."
        )

        return suggestions

    def _build_overlay_metadata(
        self,
        image_shape: Tuple[int, int],
        unified_masks: Mapping[str, np.ndarray],
        unified_heatmaps: Mapping[str, np.ndarray],
    ) -> JSONDict:
        if not self.config.enable_overlay_metadata:
            return {}

        h, w = image_shape

        overlay_metadata = {
            "image_shape": [h, w],
            "available_masks": {},
            "available_heatmaps": {},
            "recommended_overlay_alpha": self.config.heatmap_alpha,
            "encoding_note": (
                "Pipeline returns metadata for masks and heatmaps. "
                "For API responses, encode actual arrays separately as PNG, JPEG, "
                "base64, or object-storage URLs."
            ),
        }

        for name, mask in unified_masks.items():
            overlay_metadata["available_masks"][name] = {
                "shape": list(mask.shape),
                "dtype": str(mask.dtype),
                "nonzero_pixels": int(np.count_nonzero(mask)),
                "coverage_percent_of_image": round(
                    _safe_percent(float(np.count_nonzero(mask)), float(h * w)),
                    3,
                ),
            }

        for name, heatmap in unified_heatmaps.items():
            overlay_metadata["available_heatmaps"][name] = {
                "shape": list(heatmap.shape),
                "dtype": str(heatmap.dtype),
                "min": int(np.min(heatmap)) if heatmap.size else 0,
                "max": int(np.max(heatmap)) if heatmap.size else 0,
                "mean": round(float(np.mean(heatmap)), 3) if heatmap.size else 0.0,
            }

        return overlay_metadata

    def _build_future_hooks_metadata(self) -> JSONDict:
        return {
            "monet_dermatology_foundation_model": {
                "enabled": self.config.enable_foundation_model_hooks,
                "status": "hook_ready",
                "expected_use": "future dermatology foundation model embeddings or feature fusion",
            },
            "google_health_derm_foundation_embeddings": {
                "enabled": self.config.enable_foundation_model_hooks,
                "status": "hook_ready",
                "expected_use": "future embedding-level similarity and risk-pattern representation",
            },
            "dermadetectai_style_classification_references": {
                "enabled": self.config.enable_foundation_model_hooks,
                "status": "hook_ready",
                "expected_use": "future reference-based visual classification support",
            },
            "sam2_segmentation_refinement": {
                "enabled": self.config.enable_sam2_refinement_hook,
                "status": "hook_ready",
                "expected_use": "future pigmentation mask boundary refinement",
            },
            "longitudinal_tracking": {
                "enabled": self.config.enable_longitudinal_tracking_hook,
                "status": "hook_ready",
                "expected_use": "future before-after trend tracking across sessions",
            },
        }

    def _strip_arrays(self, report: Mapping[str, Any]) -> JSONDict:
        """
        Remove heavy arrays from nested detector reports while keeping metadata.
        """
        cleaned: JSONDict = {}

        for key, value in report.items():
            if isinstance(value, np.ndarray):
                cleaned[key] = {
                    "type": "ndarray",
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                }
            elif isinstance(value, Mapping):
                cleaned[key] = self._strip_arrays(value)
            elif isinstance(value, list):
                cleaned[key] = [
                    self._strip_arrays(item) if isinstance(item, Mapping) else _json_safe(item)
                    for item in value
                ]
            else:
                cleaned[key] = _json_safe(value)

        return cleaned


# ---------------------------------------------------------------------
# Optional FastAPI-friendly singleton example
# ---------------------------------------------------------------------
_default_pipeline: Optional[PigmentationAnalysisPipeline] = None


def get_pigmentation_pipeline() -> PigmentationAnalysisPipeline:
    """
    Dependency-style getter for FastAPI apps.
    """
    global _default_pipeline

    if _default_pipeline is None:
        _default_pipeline = PigmentationAnalysisPipeline()

    return _default_pipeline
