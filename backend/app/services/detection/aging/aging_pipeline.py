"""
aging_pipeline.py
=================

High-level aging analysis pipeline for an AI dermatology platform.

This module integrates:
- wrinkle_detector.py
- fine_line_analysis.py
- elasticity_estimator.py

Responsibilities:
1. Accept an input OpenCV / NumPy image.
2. Accept optional face landmarks and skin / facial region masks.
3. Run wrinkle indicator detection.
4. Run fine-line and texture analysis.
5. Run visible elasticity proxy estimation.
6. Generate an overall AI-estimated aging / skin-age visual proxy report.

Important:
- This does NOT provide a medical diagnosis.
- All outputs are AI-estimated visual indicators from image analysis.
- No clinical, dermatological, or biological age claim is made.
- Designed to support future deep aging model integration.

Author: AI Dermatology Platform
"""

from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, Union

import cv2
import numpy as np

try:
    from .wrinkle_detector import WrinkleDetector
    from .fine_line_analysis import FineLineAnalyzer
    from .elasticity_estimator import ElasticityEstimator
except ImportError:
    # Allows local script testing if running from the same folder.
    from wrinkle_detector import WrinkleDetector
    from fine_line_analysis import FineLineAnalyzer
    from elasticity_estimator import ElasticityEstimator


# -------------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------------

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


# -------------------------------------------------------------------------
# Type aliases
# -------------------------------------------------------------------------

ImageArray = np.ndarray
JsonDict = Dict[str, Any]
LandmarksInput = Optional[Union[List[Any], Tuple[Any, ...], np.ndarray, Mapping[str, Any]]]
RegionMasksInput = Optional[Mapping[str, np.ndarray]]


# -------------------------------------------------------------------------
# Enums / Constants
# -------------------------------------------------------------------------

class AgingPipelineStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class AgingIndicatorLabel(str, Enum):
    AI_ESTIMATED_VISUAL_INDICATORS = "AI-estimated visual indicators"
    NOT_MEDICAL_DIAGNOSIS = "Not a medical diagnosis"
    NOT_SKIN_AGE_DIAGNOSIS = "Not a biological or clinical skin-age diagnosis"


DEFAULT_REGION_WEIGHTS: Dict[str, float] = {
    "forehead": 0.18,
    "under_eye": 0.18,
    "crow_feet": 0.12,
    "cheeks": 0.18,
    "nasolabial": 0.12,
    "jawline": 0.14,
    "neck": 0.08,
}

AGING_SCORE_WEIGHTS: Dict[str, float] = {
    "wrinkle": 0.35,
    "fine_line": 0.30,
    "elasticity": 0.35,
}


# -------------------------------------------------------------------------
# Protocols for future modules
# -------------------------------------------------------------------------

class DeepAgingModelProtocol(Protocol):
    """
    Future integration protocol for a deep aging / skin quality model.

    The model must return JSON-safe values only.
    It should not make clinical diagnosis claims.
    """

    def predict(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput = None,
        region_masks: RegionMasksInput = None,
    ) -> JsonDict:
        ...


# -------------------------------------------------------------------------
# Config / Result dataclasses
# -------------------------------------------------------------------------

@dataclass(frozen=True)
class AgingPipelineConfig:
    """
    Configuration for AgingAnalysisPipeline.

    Attributes:
        enable_wrinkle_analysis:
            Enables wrinkle detector execution.
        enable_fine_line_analysis:
            Enables fine-line analyzer execution.
        enable_elasticity_analysis:
            Enables elasticity estimator execution.
        enable_deep_aging_model:
            Placeholder flag for future deep model.
        fail_fast:
            If True, pipeline fails immediately when any module fails.
            If False, returns partial output.
        resize_max_width:
            Optional maximum image width for processing.
            Keeps original aspect ratio.
        min_image_size:
            Minimum accepted image dimension.
        normalize_lighting:
            Applies mild lighting normalization before module execution.
        include_debug:
            Includes internal processing metadata.
        request_timeout_ms:
            Soft timing reference for observability. Does not forcibly kill execution.
    """

    enable_wrinkle_analysis: bool = True
    enable_fine_line_analysis: bool = True
    enable_elasticity_analysis: bool = True
    enable_deep_aging_model: bool = False

    fail_fast: bool = False

    resize_max_width: Optional[int] = 1600
    min_image_size: int = 128
    normalize_lighting: bool = True

    include_debug: bool = False
    request_timeout_ms: int = 10_000


@dataclass
class ModuleExecutionResult:
    module_name: str
    status: AgingPipelineStatus
    output: Optional[JsonDict]
    error: Optional[str]
    execution_time_ms: float


@dataclass
class AgingPipelineMetadata:
    request_id: Optional[str]
    pipeline_version: str
    image_shape: Tuple[int, int, int]
    processed_image_shape: Tuple[int, int, int]
    execution_time_ms: float
    modules_executed: List[str]
    modules_failed: List[str]
    label: str
    disclaimer: str


# -------------------------------------------------------------------------
# Exceptions
# -------------------------------------------------------------------------

class AgingPipelineError(Exception):
    """Base exception for aging pipeline failures."""


class InvalidImageError(AgingPipelineError):
    """Raised when the input image is invalid."""


class ModuleExecutionError(AgingPipelineError):
    """Raised when one aging module fails."""


# -------------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------------

def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _clip_float(value: Any, min_value: float = 0.0, max_value: float = 100.0) -> float:
    try:
        numeric = float(value)
        if np.isnan(numeric) or np.isinf(numeric):
            return min_value
        return float(max(min_value, min(max_value, numeric)))
    except Exception:
        return min_value


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
        if np.isnan(numeric) or np.isinf(numeric):
            return default
        return numeric
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        numeric = int(value)
        return numeric
    except Exception:
        return default


def _json_safe(value: Any) -> Any:
    """
    Recursively converts NumPy / OpenCV-heavy outputs into JSON-safe objects.

    Images, masks, and large arrays are not embedded directly. For ndarray:
    - Small 1D/2D/3D arrays with <= 200 elements are converted to lists.
    - Larger arrays are summarized by shape, dtype, min, max, mean.
    """

    if value is None:
        return None

    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return None
        return value

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, np.ndarray):
        if value.size <= 200:
            return value.tolist()

        summary: JsonDict = {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }

        try:
            if value.size > 0 and np.issubdtype(value.dtype, np.number):
                summary.update(
                    {
                        "min": _safe_float(np.min(value)),
                        "max": _safe_float(np.max(value)),
                        "mean": _safe_float(np.mean(value)),
                    }
                )
        except Exception:
            pass

        return summary

    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]

    if hasattr(value, "__dict__"):
        return _json_safe(vars(value))

    return str(value)


def _extract_score(data: Optional[Mapping[str, Any]], keys: List[str], default: float = 0.0) -> float:
    if not data:
        return default

    for key in keys:
        if key in data:
            return _clip_float(data[key])

    return default


def _extract_confidence(data: Optional[Mapping[str, Any]], default: float = 0.0) -> float:
    if not data:
        return default

    possible_keys = [
        "confidence",
        "confidence_score",
        "overall_confidence",
        "analysis_confidence",
    ]

    for key in possible_keys:
        if key in data:
            value = _safe_float(data[key], default)

            # Support both 0-1 and 0-100 style confidence.
            if value <= 1.0:
                return _clip_float(value * 100.0)
            return _clip_float(value)

    return default


def _validate_region_masks(region_masks: RegionMasksInput, image_shape: Tuple[int, int]) -> RegionMasksInput:
    if region_masks is None:
        return None

    height, width = image_shape

    validated: Dict[str, np.ndarray] = {}

    for region_name, mask in region_masks.items():
        if not isinstance(mask, np.ndarray):
            logger.warning("Ignoring region mask '%s': not a NumPy array.", region_name)
            continue

        if mask.ndim not in (2, 3):
            logger.warning("Ignoring region mask '%s': invalid mask dimensions.", region_name)
            continue

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        if mask.shape[:2] != (height, width):
            logger.warning(
                "Resizing region mask '%s' from %s to %s.",
                region_name,
                mask.shape[:2],
                (height, width),
            )
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        validated[str(region_name)] = (mask > 0).astype(np.uint8) * 255

    return validated


# -------------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------------

class AgingAnalysisPipeline:
    """
    Production-grade high-level aging analysis pipeline.

    Example:
        pipeline = AgingAnalysisPipeline()
        result = pipeline.analyze(image=image, request_id="abc-123")
    """

    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[AgingPipelineConfig] = None,
        wrinkle_detector: Optional[WrinkleDetector] = None,
        fine_line_analyzer: Optional[FineLineAnalyzer] = None,
        elasticity_estimator: Optional[ElasticityEstimator] = None,
        deep_aging_model: Optional[DeepAgingModelProtocol] = None,
    ) -> None:
        self.config = config or AgingPipelineConfig()

        self.wrinkle_detector = wrinkle_detector if wrinkle_detector is not None else WrinkleDetector()
        self.fine_line_analyzer = fine_line_analyzer if fine_line_analyzer is not None else FineLineAnalyzer()
        self.elasticity_estimator = (
            elasticity_estimator if elasticity_estimator is not None else ElasticityEstimator()
        )

        self.deep_aging_model = deep_aging_model

        logger.info(
            "Initialized AgingAnalysisPipeline | version=%s | config=%s",
            self.VERSION,
            asdict(self.config),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput = None,
        region_masks: RegionMasksInput = None,
        request_id: Optional[str] = None,
    ) -> JsonDict:
        """
        Runs the complete aging analysis pipeline.

        Args:
            image:
                Input OpenCV / NumPy image in BGR, RGB, grayscale, or BGRA format.
            face_landmarks:
                Optional MediaPipe-style landmarks or custom landmark mapping.
            region_masks:
                Optional region masks:
                {
                    "forehead": np.ndarray,
                    "left_cheek": np.ndarray,
                    "right_cheek": np.ndarray,
                    "under_eye": np.ndarray,
                    ...
                }
            request_id:
                Optional external request ID for tracing.

        Returns:
            JSON-safe structured report.
        """

        start_ms = _now_ms()

        modules: List[ModuleExecutionResult] = []

        try:
            original_image = self._validate_image(image)
            processed_image = self._prepare_image(original_image)

            validated_masks = _validate_region_masks(
                region_masks=region_masks,
                image_shape=processed_image.shape[:2],
            )

            logger.info(
                "Starting aging analysis | request_id=%s | image_shape=%s | processed_shape=%s",
                request_id,
                original_image.shape,
                processed_image.shape,
            )

            wrinkle_output: Optional[JsonDict] = None
            fine_line_output: Optional[JsonDict] = None
            elasticity_output: Optional[JsonDict] = None
            deep_model_output: Optional[JsonDict] = None

            if self.config.enable_wrinkle_analysis:
                result = self._execute_module(
                    module_name="wrinkle_detector",
                    function=lambda: self._run_wrinkle_detector(processed_image, face_landmarks, validated_masks),
                )
                modules.append(result)
                wrinkle_output = result.output

            if self.config.enable_fine_line_analysis:
                result = self._execute_module(
                    module_name="fine_line_analyzer",
                    function=lambda: self._run_fine_line_analyzer(processed_image, face_landmarks, validated_masks),
                )
                modules.append(result)
                fine_line_output = result.output

            if self.config.enable_elasticity_analysis:
                result = self._execute_module(
                    module_name="elasticity_estimator",
                    function=lambda: self._run_elasticity_estimator(
                        processed_image,
                        face_landmarks,
                        validated_masks,
                    ),
                )
                modules.append(result)
                elasticity_output = result.output

            if self.config.enable_deep_aging_model:
                result = self._execute_module(
                    module_name="deep_aging_model",
                    function=lambda: self._run_deep_aging_model(
                        processed_image,
                        face_landmarks,
                        validated_masks,
                    ),
                )
                modules.append(result)
                deep_model_output = result.output

            report = self._build_report(
                wrinkle_output=wrinkle_output,
                fine_line_output=fine_line_output,
                elasticity_output=elasticity_output,
                deep_model_output=deep_model_output,
                module_results=modules,
            )

            execution_time_ms = _now_ms() - start_ms

            metadata = AgingPipelineMetadata(
                request_id=request_id,
                pipeline_version=self.VERSION,
                image_shape=tuple(int(x) for x in original_image.shape),
                processed_image_shape=tuple(int(x) for x in processed_image.shape),
                execution_time_ms=round(execution_time_ms, 3),
                modules_executed=[m.module_name for m in modules],
                modules_failed=[
                    m.module_name for m in modules if m.status == AgingPipelineStatus.FAILED
                ],
                label=AgingIndicatorLabel.AI_ESTIMATED_VISUAL_INDICATORS.value,
                disclaimer=(
                    "This report contains AI-estimated visual indicators from image analysis only. "
                    "It is not a medical diagnosis, not a dermatology diagnosis, and not a biological "
                    "or clinical skin-age measurement."
                ),
            )

            status = self._resolve_pipeline_status(modules)

            response: JsonDict = {
                "status": status.value,
                "request_id": request_id,
                "analysis_type": "aging_visual_proxy_analysis",
                "label": AgingIndicatorLabel.AI_ESTIMATED_VISUAL_INDICATORS.value,
                "disclaimer": metadata.disclaimer,
                "overall_report": report,
                "module_outputs": {
                    "wrinkle_indicators": wrinkle_output,
                    "fine_line_indicators": fine_line_output,
                    "elasticity_indicators": elasticity_output,
                    "deep_aging_model": deep_model_output,
                },
                "module_status": [
                    {
                        "module_name": m.module_name,
                        "status": m.status.value,
                        "error": m.error,
                        "execution_time_ms": round(m.execution_time_ms, 3),
                    }
                    for m in modules
                ],
                "metadata": asdict(metadata),
            }

            logger.info(
                "Completed aging analysis | request_id=%s | status=%s | execution_time_ms=%.3f",
                request_id,
                status.value,
                execution_time_ms,
            )

            return _json_safe(response)

        except Exception as exc:
            execution_time_ms = _now_ms() - start_ms

            logger.exception(
                "Aging analysis failed | request_id=%s | error=%s",
                request_id,
                str(exc),
            )

            return _json_safe(
                {
                    "status": AgingPipelineStatus.FAILED.value,
                    "request_id": request_id,
                    "analysis_type": "aging_visual_proxy_analysis",
                    "label": AgingIndicatorLabel.AI_ESTIMATED_VISUAL_INDICATORS.value,
                    "disclaimer": (
                        "This report contains AI-estimated visual indicators from image analysis only. "
                        "It is not a medical diagnosis."
                    ),
                    "error": {
                        "type": exc.__class__.__name__,
                        "message": str(exc),
                    },
                    "overall_report": None,
                    "module_outputs": None,
                    "metadata": {
                        "request_id": request_id,
                        "pipeline_version": self.VERSION,
                        "execution_time_ms": round(execution_time_ms, 3),
                    },
                }
            )

    # ------------------------------------------------------------------
    # Image validation / preprocessing
    # ------------------------------------------------------------------

    def _validate_image(self, image: ImageArray) -> ImageArray:
        if image is None:
            raise InvalidImageError("Input image is None.")

        if not isinstance(image, np.ndarray):
            raise InvalidImageError("Input image must be a NumPy array.")

        if image.size == 0:
            raise InvalidImageError("Input image is empty.")

        if image.ndim not in (2, 3):
            raise InvalidImageError(
                f"Input image must have 2 or 3 dimensions. Got shape={image.shape}."
            )

        height, width = image.shape[:2]

        if min(height, width) < self.config.min_image_size:
            raise InvalidImageError(
                f"Input image is too small. Minimum dimension must be "
                f"{self.config.min_image_size}px. Got {width}x{height}."
            )

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        if image.ndim == 3 and image.shape[2] != 3:
            raise InvalidImageError(
                f"Input image must have 1, 3, or 4 channels. Got shape={image.shape}."
            )

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        return image.copy()

    def _prepare_image(self, image: ImageArray) -> ImageArray:
        processed = image.copy()

        if self.config.resize_max_width is not None:
            processed = self._resize_if_needed(processed, self.config.resize_max_width)

        if self.config.normalize_lighting:
            processed = self._normalize_lighting(processed)

        return processed

    @staticmethod
    def _resize_if_needed(image: ImageArray, max_width: int) -> ImageArray:
        height, width = image.shape[:2]

        if width <= max_width:
            return image

        scale = max_width / float(width)
        new_width = int(width * scale)
        new_height = int(height * scale)

        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _normalize_lighting(image: ImageArray) -> ImageArray:
        """
        Mild CLAHE-based luminance normalization.

        Avoids aggressive beautification because that could distort wrinkle,
        fine-line, and texture signals.
        """

        try:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)

            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            normalized_l = clahe.apply(l_channel)

            merged = cv2.merge((normalized_l, a_channel, b_channel))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        except Exception:
            logger.warning("Lighting normalization failed. Using original image.")
            return image

    # ------------------------------------------------------------------
    # Module execution wrapper
    # ------------------------------------------------------------------

    def _execute_module(self, module_name: str, function: Any) -> ModuleExecutionResult:
        start_ms = _now_ms()

        try:
            output = function()
            output = _json_safe(output)

            return ModuleExecutionResult(
                module_name=module_name,
                status=AgingPipelineStatus.SUCCESS,
                output=output,
                error=None,
                execution_time_ms=_now_ms() - start_ms,
            )

        except Exception as exc:
            logger.exception("Module failed | module=%s | error=%s", module_name, str(exc))

            if self.config.fail_fast:
                raise ModuleExecutionError(
                    f"Module '{module_name}' failed: {str(exc)}"
                ) from exc

            return ModuleExecutionResult(
                module_name=module_name,
                status=AgingPipelineStatus.FAILED,
                output=None,
                error=str(exc),
                execution_time_ms=_now_ms() - start_ms,
            )

    # ------------------------------------------------------------------
    # Module adapters
    # ------------------------------------------------------------------

    def _run_wrinkle_detector(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput,
        region_masks: RegionMasksInput,
    ) -> JsonDict:
        detector = self.wrinkle_detector

        if hasattr(detector, "analyze"):
            return detector.analyze(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(detector, "detect"):
            return detector.detect(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(detector, "detect_wrinkles"):
            return detector.detect_wrinkles(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        raise AttributeError(
            "WrinkleDetector must expose one of: analyze(), detect(), detect_wrinkles()."
        )

    def _run_fine_line_analyzer(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput,
        region_masks: RegionMasksInput,
    ) -> JsonDict:
        analyzer = self.fine_line_analyzer

        if hasattr(analyzer, "analyze"):
            return analyzer.analyze(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(analyzer, "analyze_fine_lines"):
            return analyzer.analyze_fine_lines(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(analyzer, "detect"):
            return analyzer.detect(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        raise AttributeError(
            "FineLineAnalyzer must expose one of: analyze(), analyze_fine_lines(), detect()."
        )

    def _run_elasticity_estimator(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput,
        region_masks: RegionMasksInput,
    ) -> JsonDict:
        estimator = self.elasticity_estimator

        if hasattr(estimator, "estimate"):
            return estimator.estimate(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(estimator, "analyze"):
            return estimator.analyze(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        if hasattr(estimator, "estimate_elasticity"):
            return estimator.estimate_elasticity(
                image=image,
                face_landmarks=face_landmarks,
                region_masks=region_masks,
            )

        raise AttributeError(
            "ElasticityEstimator must expose one of: estimate(), analyze(), estimate_elasticity()."
        )

    def _run_deep_aging_model(
        self,
        image: ImageArray,
        face_landmarks: LandmarksInput,
        region_masks: RegionMasksInput,
    ) -> Optional[JsonDict]:
        """
        Future hook for deep learning aging / skin quality models.

        No fake prediction is generated.
        If enabled but no model is supplied, the output clearly says unavailable.
        """

        if self.deep_aging_model is None:
            return {
                "available": False,
                "message": (
                    "Deep aging model is not configured. No deep model prediction was generated."
                ),
            }

        prediction = self.deep_aging_model.predict(
            image=image,
            face_landmarks=face_landmarks,
            region_masks=region_masks,
        )

        return {
            "available": True,
            "label": AgingIndicatorLabel.AI_ESTIMATED_VISUAL_INDICATORS.value,
            "prediction": _json_safe(prediction),
        }

    # ------------------------------------------------------------------
    # Report construction
    # ------------------------------------------------------------------

    def _build_report(
        self,
        wrinkle_output: Optional[JsonDict],
        fine_line_output: Optional[JsonDict],
        elasticity_output: Optional[JsonDict],
        deep_model_output: Optional[JsonDict],
        module_results: List[ModuleExecutionResult],
    ) -> JsonDict:
        wrinkle_score = self._normalize_wrinkle_score(wrinkle_output)
        fine_line_score = self._normalize_fine_line_score(fine_line_output)
        elasticity_score = self._normalize_elasticity_score(elasticity_output)

        available_scores: Dict[str, float] = {}

        if wrinkle_output is not None:
            available_scores["wrinkle"] = wrinkle_score

        if fine_line_output is not None:
            available_scores["fine_line"] = fine_line_score

        if elasticity_output is not None:
            available_scores["elasticity"] = elasticity_score

        overall_aging_score = self._weighted_score(available_scores)

        visual_age_proxy_band = self._score_to_visual_band(overall_aging_score)

        confidence = self._calculate_overall_confidence(
            wrinkle_output=wrinkle_output,
            fine_line_output=fine_line_output,
            elasticity_output=elasticity_output,
            module_results=module_results,
        )

        region_report = self._build_region_report(
            wrinkle_output=wrinkle_output,
            fine_line_output=fine_line_output,
            elasticity_output=elasticity_output,
        )

        strongest_indicators = self._identify_strongest_indicators(
            wrinkle_score=wrinkle_score,
            fine_line_score=fine_line_score,
            elasticity_score=elasticity_score,
            wrinkle_output=wrinkle_output,
            fine_line_output=fine_line_output,
            elasticity_output=elasticity_output,
        )

        explanation = self._generate_explanation(
            overall_score=overall_aging_score,
            visual_band=visual_age_proxy_band,
            wrinkle_score=wrinkle_score,
            fine_line_score=fine_line_score,
            elasticity_score=elasticity_score,
            confidence=confidence,
            failed_modules=[m.module_name for m in module_results if m.status == AgingPipelineStatus.FAILED],
        )

        return {
            "label": AgingIndicatorLabel.AI_ESTIMATED_VISUAL_INDICATORS.value,
            "aging_visual_proxy_score": round(overall_aging_score, 2),
            "score_scale": {
                "min": 0,
                "max": 100,
                "meaning": (
                    "Higher score means stronger visible aging-related image indicators. "
                    "This is not a biological age estimate."
                ),
            },
            "visual_age_proxy_band": visual_age_proxy_band,
            "confidence_score": round(confidence, 2),
            "component_scores": {
                "wrinkle_indicator_score": round(wrinkle_score, 2),
                "fine_line_indicator_score": round(fine_line_score, 2),
                "elasticity_laxity_indicator_score": round(elasticity_score, 2),
            },
            "region_wise_indicators": region_report,
            "strongest_visual_indicators": strongest_indicators,
            "deep_model_output": deep_model_output,
            "explanation": explanation,
            "disclaimer": (
                "This is an AI-estimated visual proxy report based on image features such as "
                "wrinkle-like lines, fine texture lines, smoothness, and facial geometry proxies. "
                "It is not a medical diagnosis and not a clinical skin-age measurement."
            ),
        }

    def _normalize_wrinkle_score(self, output: Optional[Mapping[str, Any]]) -> float:
        if not output:
            return 0.0

        score = _extract_score(
            output,
            keys=[
                "wrinkle_score",
                "overall_wrinkle_score",
                "severity_score",
                "aging_score",
                "score",
            ],
            default=-1.0,
        )

        if score >= 0:
            return score

        wrinkle_count = _safe_int(output.get("wrinkle_count", 0))
        affected_regions = output.get("affected_facial_regions", output.get("affected_regions", []))

        region_factor = len(affected_regions) if isinstance(affected_regions, list) else 0

        estimated = min(100.0, wrinkle_count * 4.0 + region_factor * 8.0)
        return _clip_float(estimated)

    def _normalize_fine_line_score(self, output: Optional[Mapping[str, Any]]) -> float:
        if not output:
            return 0.0

        score = _extract_score(
            output,
            keys=[
                "fine_line_score",
                "overall_fine_line_score",
                "texture_aging_score",
                "aging_score",
                "score",
            ],
            default=-1.0,
        )

        if score >= 0:
            return score

        density = _safe_float(output.get("fine_line_density", 0.0))
        roughness = _safe_float(output.get("texture_roughness", 0.0))

        estimated = min(100.0, density * 70.0 + roughness * 30.0)
        return _clip_float(estimated)

    def _normalize_elasticity_score(self, output: Optional[Mapping[str, Any]]) -> float:
        """
        Converts elasticity output into an aging/laxity indicator score.

        If ElasticityEstimator returns elasticity_score where higher means better elasticity,
        we invert it because this pipeline's overall score means stronger aging indicators.
        """

        if not output:
            return 0.0

        if "laxity_score" in output:
            return _clip_float(output["laxity_score"])

        if "sagging_score" in output:
            return _clip_float(output["sagging_score"])

        elasticity_score = _extract_score(
            output,
            keys=[
                "elasticity_score",
                "skin_firmness_proxy_score",
                "firmness_score",
                "cheek_firmness_proxy",
                "score",
            ],
            default=-1.0,
        )

        if elasticity_score >= 0:
            return _clip_float(100.0 - elasticity_score)

        sagging_indicators = output.get("sagging_indicators", {})
        if isinstance(sagging_indicators, Mapping):
            values = [
                _safe_float(v)
                for v in sagging_indicators.values()
                if isinstance(v, (int, float, np.integer, np.floating))
            ]
            if values:
                return _clip_float(float(np.mean(values)))

        return 0.0

    def _weighted_score(self, available_scores: Mapping[str, float]) -> float:
        if not available_scores:
            return 0.0

        total_weight = 0.0
        weighted_sum = 0.0

        for key, score in available_scores.items():
            weight = AGING_SCORE_WEIGHTS.get(key, 0.0)
            weighted_sum += _clip_float(score) * weight
            total_weight += weight

        if total_weight <= 0:
            return 0.0

        return _clip_float(weighted_sum / total_weight)

    def _score_to_visual_band(self, score: float) -> str:
        score = _clip_float(score)

        if score < 15:
            return "minimal_visible_aging_indicators"
        if score < 35:
            return "mild_visible_aging_indicators"
        if score < 60:
            return "moderate_visible_aging_indicators"
        if score < 80:
            return "prominent_visible_aging_indicators"
        return "strong_visible_aging_indicators"

    def _calculate_overall_confidence(
        self,
        wrinkle_output: Optional[Mapping[str, Any]],
        fine_line_output: Optional[Mapping[str, Any]],
        elasticity_output: Optional[Mapping[str, Any]],
        module_results: List[ModuleExecutionResult],
    ) -> float:
        confidences: List[float] = []

        for output in [wrinkle_output, fine_line_output, elasticity_output]:
            if output is not None:
                confidences.append(_extract_confidence(output, default=60.0))

        if not confidences:
            return 0.0

        base_confidence = float(np.mean(confidences))

        failed_count = sum(1 for m in module_results if m.status == AgingPipelineStatus.FAILED)
        total_count = max(1, len(module_results))

        failure_penalty = (failed_count / total_count) * 35.0

        return _clip_float(base_confidence - failure_penalty)

    def _build_region_report(
        self,
        wrinkle_output: Optional[Mapping[str, Any]],
        fine_line_output: Optional[Mapping[str, Any]],
        elasticity_output: Optional[Mapping[str, Any]],
    ) -> JsonDict:
        region_report: JsonDict = {}

        possible_region_keys = [
            "region_wise_indicators",
            "region_metrics",
            "regions",
            "region_scores",
            "region_density_stats",
        ]

        for source_name, output in [
            ("wrinkle", wrinkle_output),
            ("fine_line", fine_line_output),
            ("elasticity", elasticity_output),
        ]:
            if not output:
                continue

            region_data = None

            for key in possible_region_keys:
                if key in output and isinstance(output[key], Mapping):
                    region_data = output[key]
                    break

            if region_data is None:
                continue

            for region_name, values in region_data.items():
                region_name = str(region_name)

                if region_name not in region_report:
                    region_report[region_name] = {}

                region_report[region_name][f"{source_name}_indicators"] = _json_safe(values)

        return region_report

    def _identify_strongest_indicators(
        self,
        wrinkle_score: float,
        fine_line_score: float,
        elasticity_score: float,
        wrinkle_output: Optional[Mapping[str, Any]],
        fine_line_output: Optional[Mapping[str, Any]],
        elasticity_output: Optional[Mapping[str, Any]],
    ) -> List[JsonDict]:
        indicators = [
            {
                "indicator": "wrinkle_like_line_visibility",
                "score": round(_clip_float(wrinkle_score), 2),
                "source": "wrinkle_detector",
                "description": "Visible wrinkle-like line and fold indicators.",
            },
            {
                "indicator": "fine_line_texture_visibility",
                "score": round(_clip_float(fine_line_score), 2),
                "source": "fine_line_analyzer",
                "description": "Fine-line density, roughness, and micro-texture indicators.",
            },
            {
                "indicator": "elasticity_laxity_visibility",
                "score": round(_clip_float(elasticity_score), 2),
                "source": "elasticity_estimator",
                "description": "Visible firmness, sagging, and facial geometry proxy indicators.",
            },
        ]

        indicators.sort(key=lambda item: item["score"], reverse=True)

        return indicators

    def _generate_explanation(
        self,
        overall_score: float,
        visual_band: str,
        wrinkle_score: float,
        fine_line_score: float,
        elasticity_score: float,
        confidence: float,
        failed_modules: List[str],
    ) -> str:
        parts = [
            (
                f"The overall aging visual proxy score is {overall_score:.1f}/100, "
                f"categorized as '{visual_band}'."
            ),
            (
                "This score combines AI-estimated wrinkle-like line indicators, "
                "fine-line and texture indicators, and visible elasticity/laxity proxy indicators."
            ),
            (
                f"Component scores: wrinkle indicators {wrinkle_score:.1f}/100, "
                f"fine-line indicators {fine_line_score:.1f}/100, "
                f"elasticity/laxity indicators {elasticity_score:.1f}/100."
            ),
            f"The confidence score is {confidence:.1f}/100.",
        ]

        if failed_modules:
            parts.append(
                "Some modules failed and the report is partial. Failed modules: "
                + ", ".join(failed_modules)
                + "."
            )

        parts.append(
            "This is not a diagnosis and does not estimate biological age. "
            "It only describes visible image-based skin aging indicators."
        )

        return " ".join(parts)

    def _resolve_pipeline_status(
        self,
        modules: List[ModuleExecutionResult],
    ) -> AgingPipelineStatus:
        if not modules:
            return AgingPipelineStatus.FAILED

        failed_count = sum(1 for m in modules if m.status == AgingPipelineStatus.FAILED)

        if failed_count == 0:
            return AgingPipelineStatus.SUCCESS

        if failed_count < len(modules):
            return AgingPipelineStatus.PARTIAL_SUCCESS

        return AgingPipelineStatus.FAILED
