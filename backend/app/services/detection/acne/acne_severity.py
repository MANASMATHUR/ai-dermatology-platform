"""
acne_heatmap.py
===============
Production-grade acne heatmap generation service for AI dermatology platform.

Responsibilities:
- Generate acne density heatmaps
- Generate transparent heatmap overlays
- Generate bounding box visualization
- Generate severity-colored lesion maps
- Support facial-region-aware heatmaps
- Compute global and region-wise density scores
- Return FastAPI-compatible JSON-safe reports

Important:
- This module does NOT diagnose acne.
- It only visualizes AI-estimated acne lesion density and severity hints.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)

logger.setLevel(logging.INFO)


# =============================================================================
# Constants
# =============================================================================

SUPPORTED_REGIONS: tuple[str, ...] = (
    "forehead",
    "left_cheek",
    "right_cheek",
    "nose",
    "chin",
    "jawline",
)

UNKNOWN_REGION = "unknown"

DEFAULT_CLASS_SEVERITY_WEIGHTS: dict[str, float] = {
    "blackhead": 0.30,
    "whitehead": 0.30,
    "papule": 0.55,
    "pustule": 0.70,
    "nodule": 0.90,
    "cystic_acne": 1.00,
    "non_acne": 0.00,
    "unknown": 0.00,
}

SEVERITY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "none": (180, 180, 180),
    "low": (0, 255, 255),
    "medium": (0, 165, 255),
    "high": (0, 0, 255),
}

REGION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "forehead": (255, 180, 0),
    "left_cheek": (255, 0, 180),
    "right_cheek": (180, 0, 255),
    "nose": (0, 255, 180),
    "chin": (180, 255, 0),
    "jawline": (0, 180, 255),
    "unknown": (160, 160, 160),
}


# =============================================================================
# Enums
# =============================================================================

class ImageColorFormat(str, Enum):
    BGR = "bgr"
    RGB = "rgb"


class ImageReturnMode(str, Enum):
    ARRAY = "array"
    BASE64 = "base64"
    NONE = "none"


class EstimatedDensityLevel(str, Enum):
    CLEAR = "clear"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# =============================================================================
# Dataclasses
# =============================================================================

@dataclass(slots=True)
class AcneHeatmapConfig:
    overlay_alpha: float = 0.45
    lesion_map_alpha: float = 0.55
    region_overlay_alpha: float = 0.35

    min_confidence: float = 0.05
    unknown_class_weight: float = 0.0

    min_gaussian_sigma: float = 6.0
    max_gaussian_sigma: float = 90.0
    gaussian_sigma_scale: float = 0.40

    density_normalization_factor: float = 750.0
    region_density_normalization_factor: float = 650.0

    bbox_thickness: int = 2
    draw_labels: bool = True
    heatmap_colormap: int = cv2.COLORMAP_JET

    class_severity_weights: dict[str, float] = field(
        default_factory=lambda: DEFAULT_CLASS_SEVERITY_WEIGHTS.copy()
    )


@dataclass(slots=True)
class AcneDetection:
    bbox: tuple[int, int, int, int]
    class_name: str
    confidence: float
    area: float
    center: tuple[int, int]
    facial_region: str
    severity_weight: float

    @classmethod
    def from_raw(
        cls,
        raw: dict[str, Any],
        image_width: int,
        image_height: int,
        config: AcneHeatmapConfig,
    ) -> Optional["AcneDetection"]:
        try:
            bbox = raw.get("bbox") or raw.get("box") or raw.get("xyxy")

            if bbox is None or len(bbox) != 4:
                logger.warning("Skipping detection without valid bbox: %s", raw)
                return None

            x1, y1, x2, y2 = [float(v) for v in bbox]

            x1 = int(round(max(0, min(image_width - 1, x1))))
            y1 = int(round(max(0, min(image_height - 1, y1))))
            x2 = int(round(max(0, min(image_width - 1, x2))))
            y2 = int(round(max(0, min(image_height - 1, y2))))

            if x2 <= x1 or y2 <= y1:
                logger.warning("Skipping invalid bbox: %s", bbox)
                return None

            class_name = str(
                raw.get("class_name")
                or raw.get("label")
                or raw.get("class")
                or "unknown"
            ).strip().lower()

            confidence = float(raw.get("confidence", raw.get("score", 1.0)))
            confidence = float(np.clip(confidence, 0.0, 1.0))

            if confidence < config.min_confidence:
                return None

            area = float(raw.get("area", (x2 - x1) * (y2 - y1)))
            area = max(1.0, area)

            center = raw.get("center")
            if center and len(center) == 2:
                cx, cy = int(center[0]), int(center[1])
            else:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

            region = str(
                raw.get("facial_region")
                or raw.get("region")
                or UNKNOWN_REGION
            ).strip().lower()

            if region not in SUPPORTED_REGIONS:
                region = UNKNOWN_REGION

            severity_weight = config.class_severity_weights.get(
                class_name,
                config.unknown_class_weight,
            )

            return cls(
                bbox=(x1, y1, x2, y2),
                class_name=class_name,
                confidence=confidence,
                area=area,
                center=(cx, cy),
                facial_region=region,
                severity_weight=float(severity_weight),
            )

        except Exception as exc:
            logger.warning("Failed to parse detection %s: %s", raw, exc)
            return None

    def weighted_intensity(self) -> float:
        return float(self.confidence * self.severity_weight * np.sqrt(self.area))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "area": round(float(self.area), 6),
            "center": list(self.center),
            "facial_region": self.facial_region,
            "severity_weight": round(float(self.severity_weight), 6),
        }


@dataclass(slots=True)
class RegionDensityStats:
    region: str
    lesion_count: int
    region_area_px: int
    total_lesion_area_px: float
    total_weighted_intensity: float
    average_confidence: float
    density_score: float
    ai_estimated_density_level: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "lesion_count": int(self.lesion_count),
            "region_area_px": int(self.region_area_px),
            "total_lesion_area_px": round(float(self.total_lesion_area_px), 6),
            "total_weighted_intensity": round(float(self.total_weighted_intensity), 6),
            "average_confidence": round(float(self.average_confidence), 6),
            "density_score": round(float(self.density_score), 6),
            "ai_estimated_density_level": self.ai_estimated_density_level,
        }


# =============================================================================
# Main Generator
# =============================================================================

class AcneHeatmapGenerator:
    """
    Production-grade acne heatmap generator.

    Input image:
        np.ndarray in BGR or RGB.

    Input detections:
        List of dicts from acne_detector/acne_classifier.

    Optional region_map:
        Either:
        1. Dict[str, np.ndarray] where each value is a binary mask.
        2. np.ndarray label map with integer IDs:
            1 = forehead
            2 = left_cheek
            3 = right_cheek
            4 = nose
            5 = chin
            6 = jawline
    """

    REGION_ID_MAP: dict[int, str] = {
        1: "forehead",
        2: "left_cheek",
        3: "right_cheek",
        4: "nose",
        5: "chin",
        6: "jawline",
    }

    def __init__(self, config: Optional[AcneHeatmapConfig] = None) -> None:
        self.config = config or AcneHeatmapConfig()

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def generate(
        self,
        image: np.ndarray,
        detections: list[dict[str, Any]],
        region_map: Optional[dict[str, np.ndarray] | np.ndarray] = None,
        image_color_format: ImageColorFormat | str = ImageColorFormat.BGR,
        output_dir: Optional[str | Path] = None,
        image_return_mode: ImageReturnMode | str = ImageReturnMode.ARRAY,
    ) -> dict[str, Any]:
        try:
            image_bgr = self._prepare_image(image, image_color_format)
            height, width = image_bgr.shape[:2]

            parsed_detections = self._parse_detections(
                detections=detections,
                image_width=width,
                image_height=height,
            )

            normalized_region_masks = self._prepare_region_masks(
                region_map=region_map,
                image_shape=(height, width),
            )

            parsed_detections = self._assign_regions_from_masks(
                detections=parsed_detections,
                region_masks=normalized_region_masks,
            )

            density_map = self._build_density_map(
                image_shape=(height, width),
                detections=parsed_detections,
            )

            heatmap = self._density_to_colormap(density_map)
            overlay = self._create_overlay(image_bgr, heatmap)
            bbox_visualization = self._draw_bounding_boxes(image_bgr, parsed_detections)
            lesion_map = self._draw_lesion_map(image_bgr, parsed_detections)
            region_overlay = self._draw_region_overlay(image_bgr, normalized_region_masks)

            global_density_score = self._compute_global_density_score(
                detections=parsed_detections,
                image_area_px=height * width,
            )

            region_stats = self._compute_region_stats(
                detections=parsed_detections,
                region_masks=normalized_region_masks,
                image_shape=(height, width),
            )

            saved_files: dict[str, str] = {}
            if output_dir is not None:
                saved_files = self._save_outputs(
                    output_dir=output_dir,
                    heatmap=heatmap,
                    overlay=overlay,
                    bbox_visualization=bbox_visualization,
                    lesion_map=lesion_map,
                    region_overlay=region_overlay,
                )

            images = self._format_images(
                images={
                    "heatmap_image": heatmap,
                    "overlay_image": overlay,
                    "bbox_visualization": bbox_visualization,
                    "severity_lesion_map": lesion_map,
                    "region_overlay": region_overlay,
                },
                mode=ImageReturnMode(image_return_mode),
            )

            report: dict[str, Any] = {
                "success": True,
                "module": "acne_heatmap",
                "version": "2.0.0",
                "message": "AI-estimated acne heatmap generated successfully.",
                "image_shape": {
                    "height": int(height),
                    "width": int(width),
                    "channels": int(image_bgr.shape[2]),
                },
                "lesion_count": int(len(parsed_detections)),
                "acne_density_score": round(float(global_density_score), 6),
                "ai_estimated_density_level": self._density_level(global_density_score),
                "region_density_stats": {
                    region: stats.to_dict()
                    for region, stats in region_stats.items()
                },
                "detections_used": [
                    detection.to_dict()
                    for detection in parsed_detections
                ],
                "saved_files": saved_files,
                "images": images,
            }

            return report

        except Exception as exc:
            logger.exception("Acne heatmap generation failed")
            raise RuntimeError(f"Acne heatmap generation failed: {exc}") from exc

    def generate_fastapi_response(
        self,
        image: np.ndarray,
        detections: list[dict[str, Any]],
        region_map: Optional[dict[str, np.ndarray] | np.ndarray] = None,
        image_color_format: ImageColorFormat | str = ImageColorFormat.BGR,
        output_dir: Optional[str | Path] = None,
        include_base64_images: bool = False,
    ) -> dict[str, Any]:
        """
        Recommended FastAPI response method.

        For production APIs:
        - Use include_base64_images=False.
        - Save files to disk/object storage.
        - Return URLs or saved paths.
        """

        return self.generate(
            image=image,
            detections=detections,
            region_map=region_map,
            image_color_format=image_color_format,
            output_dir=output_dir,
            image_return_mode=(
                ImageReturnMode.BASE64 if include_base64_images else ImageReturnMode.NONE
            ),
        )

    # -------------------------------------------------------------------------
    # Input Handling
    # -------------------------------------------------------------------------

    def _prepare_image(
        self,
        image: np.ndarray,
        image_color_format: ImageColorFormat | str,
    ) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.size == 0:
            raise ValueError("image is empty")

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be HxWx3 or grayscale")

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        color_format = ImageColorFormat(image_color_format)

        if color_format == ImageColorFormat.RGB:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        return image.copy()

    def _parse_detections(
        self,
        detections: list[dict[str, Any]],
        image_width: int,
        image_height: int,
    ) -> list[AcneDetection]:
        if detections is None:
            return []

        if not isinstance(detections, list):
            raise TypeError("detections must be a list of dictionaries")

        parsed: list[AcneDetection] = []

        for raw in detections:
            if not isinstance(raw, dict):
                logger.warning("Skipping non-dict detection: %s", raw)
                continue

            detection = AcneDetection.from_raw(
                raw=raw,
                image_width=image_width,
                image_height=image_height,
                config=self.config,
            )

            if detection is not None:
                parsed.append(detection)

        return parsed

    def _prepare_region_masks(
        self,
        region_map: Optional[dict[str, np.ndarray] | np.ndarray],
        image_shape: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        height, width = image_shape

        masks: dict[str, np.ndarray] = {
            region: np.zeros((height, width), dtype=np.uint8)
            for region in SUPPORTED_REGIONS
        }

        if region_map is None:
            return masks

        if isinstance(region_map, dict):
            for region, mask in region_map.items():
                region = str(region).lower()

                if region not in SUPPORTED_REGIONS:
                    logger.warning("Ignoring unsupported region mask: %s", region)
                    continue

                masks[region] = self._normalize_mask(mask, image_shape)

            return masks

        if isinstance(region_map, np.ndarray):
            if region_map.shape[:2] != image_shape:
                region_map = cv2.resize(
                    region_map,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            for region_id, region_name in self.REGION_ID_MAP.items():
                masks[region_name] = (region_map == region_id).astype(np.uint8) * 255

            return masks

        raise TypeError("region_map must be None, dict[str, np.ndarray], or np.ndarray")

    def _normalize_mask(
        self,
        mask: np.ndarray,
        image_shape: tuple[int, int],
    ) -> np.ndarray:
        if not isinstance(mask, np.ndarray):
            raise TypeError("region mask must be a NumPy array")

        height, width = image_shape

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        if mask.shape[:2] != image_shape:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        return (mask > 0).astype(np.uint8) * 255

    def _assign_regions_from_masks(
        self,
        detections: list[AcneDetection],
        region_masks: dict[str, np.ndarray],
    ) -> list[AcneDetection]:
        assigned: list[AcneDetection] = []

        has_any_mask = any(mask.sum() > 0 for mask in region_masks.values())

        if not has_any_mask:
            return detections

        for det in detections:
            cx, cy = det.center

            assigned_region = det.facial_region

            for region, mask in region_masks.items():
                if mask[cy, cx] > 0:
                    assigned_region = region
                    break

            assigned.append(
                AcneDetection(
                    bbox=det.bbox,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    area=det.area,
                    center=det.center,
                    facial_region=assigned_region,
                    severity_weight=det.severity_weight,
                )
            )

        return assigned

    # -------------------------------------------------------------------------
    # Heatmap Logic
    # -------------------------------------------------------------------------

    def _build_density_map(
        self,
        image_shape: tuple[int, int],
        detections: list[AcneDetection],
    ) -> np.ndarray:
        height, width = image_shape
        density = np.zeros((height, width), dtype=np.float32)

        for det in detections:
            if det.severity_weight <= 0:
                continue

            x1, y1, x2, y2 = det.bbox
            cx, cy = det.center

            lesion_width = max(1, x2 - x1)
            lesion_height = max(1, y2 - y1)
            lesion_area = lesion_width * lesion_height

            sigma = np.sqrt(lesion_area) * self.config.gaussian_sigma_scale
            sigma = float(
                np.clip(
                    sigma,
                    self.config.min_gaussian_sigma,
                    self.config.max_gaussian_sigma,
                )
            )

            intensity = det.weighted_intensity()

            impulse = np.zeros_like(density)
            cv2.circle(
                impulse,
                (cx, cy),
                max(2, int(sigma)),
                float(intensity),
                thickness=-1,
            )

            blurred = cv2.GaussianBlur(
                impulse,
                ksize=(0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
            )

            density += blurred

        if density.max() > 0:
            density /= density.max()

        return density

    def _density_to_colormap(self, density_map: np.ndarray) -> np.ndarray:
        density_u8 = np.clip(density_map * 255, 0, 255).astype(np.uint8)
        return cv2.applyColorMap(density_u8, self.config.heatmap_colormap)

    def _create_overlay(self, image_bgr: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        alpha = float(np.clip(self.config.overlay_alpha, 0.0, 1.0))
        return cv2.addWeighted(image_bgr, 1.0 - alpha, heatmap, alpha, 0)

    # -------------------------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------------------------

    def _draw_bounding_boxes(
        self,
        image_bgr: np.ndarray,
        detections: list[AcneDetection],
    ) -> np.ndarray:
        output = image_bgr.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            level = self._weight_level(det.severity_weight)
            color = SEVERITY_COLORS_BGR[level]

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                self.config.bbox_thickness,
            )

            if self.config.draw_labels:
                label = f"{det.class_name} {det.confidence:.2f}"
                self._draw_label(output, label, x1, y1, color)

        return output

    def _draw_lesion_map(
        self,
        image_bgr: np.ndarray,
        detections: list[AcneDetection],
    ) -> np.ndarray:
        overlay = image_bgr.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx, cy = det.center

            radius = max(3, int(max(x2 - x1, y2 - y1) / 2))
            level = self._weight_level(det.severity_weight)
            color = SEVERITY_COLORS_BGR[level]

            cv2.circle(overlay, (cx, cy), radius, color, thickness=-1)

        alpha = float(np.clip(self.config.lesion_map_alpha, 0.0, 1.0))
        return cv2.addWeighted(image_bgr, 1.0 - alpha, overlay, alpha, 0)

    def _draw_region_overlay(
        self,
        image_bgr: np.ndarray,
        region_masks: dict[str, np.ndarray],
    ) -> np.ndarray:
        overlay = image_bgr.copy()

        for region, mask in region_masks.items():
            if mask.sum() == 0:
                continue

            color = REGION_COLORS_BGR.get(region, REGION_COLORS_BGR[UNKNOWN_REGION])
            colored = np.zeros_like(image_bgr)
            colored[:] = color

            overlay = np.where(mask[..., None] > 0, colored, overlay)

        alpha = float(np.clip(self.config.region_overlay_alpha, 0.0, 1.0))
        return cv2.addWeighted(image_bgr, 1.0 - alpha, overlay, alpha, 0)

    def _draw_label(
        self,
        image: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1

        text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
        text_w, text_h = text_size

        y_label = max(y - 8, text_h + 8)

        cv2.rectangle(
            image,
            (x, y_label - text_h - 6),
            (x + text_w + 8, y_label + 4),
            color,
            thickness=-1,
        )

        cv2.putText(
            image,
            label,
            (x + 4, y_label - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    # -------------------------------------------------------------------------
    # Scoring
    # -------------------------------------------------------------------------

    def _compute_global_density_score(
        self,
        detections: list[AcneDetection],
        image_area_px: int,
    ) -> float:
        if not detections or image_area_px <= 0:
            return 0.0

        total_intensity = sum(det.weighted_intensity() for det in detections)

        score = (
            total_intensity
            / max(1.0, np.sqrt(float(image_area_px)))
            * self.config.density_normalization_factor
        )

        return float(np.clip(score, 0.0, 100.0))

    def _compute_region_stats(
        self,
        detections: list[AcneDetection],
        region_masks: dict[str, np.ndarray],
        image_shape: tuple[int, int],
    ) -> dict[str, RegionDensityStats]:
        height, width = image_shape
        fallback_region_area = int((height * width) / max(1, len(SUPPORTED_REGIONS)))

        stats: dict[str, RegionDensityStats] = {}

        for region in (*SUPPORTED_REGIONS, UNKNOWN_REGION):
            region_detections = [
                det for det in detections if det.facial_region == region
            ]

            if region in region_masks and region_masks[region].sum() > 0:
                region_area_px = int(np.count_nonzero(region_masks[region]))
            elif region == UNKNOWN_REGION:
                region_area_px = height * width
            else:
                region_area_px = fallback_region_area

            lesion_count = len(region_detections)

            if lesion_count == 0:
                stats[region] = RegionDensityStats(
                    region=region,
                    lesion_count=0,
                    region_area_px=region_area_px,
                    total_lesion_area_px=0.0,
                    total_weighted_intensity=0.0,
                    average_confidence=0.0,
                    density_score=0.0,
                    ai_estimated_density_level=EstimatedDensityLevel.CLEAR.value,
                )
                continue

            total_lesion_area = sum(det.area for det in region_detections)
            total_intensity = sum(det.weighted_intensity() for det in region_detections)
            avg_confidence = float(np.mean([det.confidence for det in region_detections]))

            density_score = (
                total_intensity
                / max(1.0, np.sqrt(float(region_area_px)))
                * self.config.region_density_normalization_factor
            )

            density_score = float(np.clip(density_score, 0.0, 100.0))

            stats[region] = RegionDensityStats(
                region=region,
                lesion_count=lesion_count,
                region_area_px=region_area_px,
                total_lesion_area_px=total_lesion_area,
                total_weighted_intensity=total_intensity,
                average_confidence=avg_confidence,
                density_score=density_score,
                ai_estimated_density_level=self._density_level(density_score),
            )

        return stats

    def _density_level(self, score: float) -> str:
        if score <= 0:
            return EstimatedDensityLevel.CLEAR.value
        if score < 25:
            return EstimatedDensityLevel.LOW.value
        if score < 60:
            return EstimatedDensityLevel.MEDIUM.value
        return EstimatedDensityLevel.HIGH.value

    def _weight_level(self, weight: float) -> Literal["none", "low", "medium", "high"]:
        if weight <= 0:
            return "none"
        if weight < 0.5:
            return "low"
        if weight < 0.8:
            return "medium"
        return "high"

    # -------------------------------------------------------------------------
    # Output Handling
    # -------------------------------------------------------------------------

    def _save_outputs(
        self,
        output_dir: str | Path,
        heatmap: np.ndarray,
        overlay: np.ndarray,
        bbox_visualization: np.ndarray,
        lesion_map: np.ndarray,
        region_overlay: np.ndarray,
    ) -> dict[str, str]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files = {
            "heatmap_image": output_dir / "acne_heatmap.png",
            "overlay_image": output_dir / "acne_overlay.png",
            "bbox_visualization": output_dir / "acne_bounding_boxes.png",
            "severity_lesion_map": output_dir / "acne_lesion_map.png",
            "region_overlay": output_dir / "acne_region_overlay.png",
        }

        image_map = {
            "heatmap_image": heatmap,
            "overlay_image": overlay,
            "bbox_visualization": bbox_visualization,
            "severity_lesion_map": lesion_map,
            "region_overlay": region_overlay,
        }

        saved: dict[str, str] = {}

        for key, path in files.items():
            success = cv2.imwrite(str(path), image_map[key])
            if not success:
                raise IOError(f"Failed to save {key} to {path}")
            saved[key] = str(path)

        logger.info("Saved acne heatmap outputs to %s", output_dir)
        return saved

    def _format_images(
        self,
        images: dict[str, np.ndarray],
        mode: ImageReturnMode,
    ) -> dict[str, Any]:
        if mode == ImageReturnMode.NONE:
            return {}

        if mode == ImageReturnMode.ARRAY:
            return images

        if mode == ImageReturnMode.BASE64:
            return {
                key: self._encode_base64_png(image)
                for key, image in images.items()
            }

        raise ValueError(f"Unsupported image return mode: {mode}")

    def _encode_base64_png(self, image: np.ndarray) -> str:
        success, encoded = cv2.imencode(".png", image)

        if not success:
            raise RuntimeError("Failed to encode image as PNG")

        return base64.b64encode(encoded.tobytes()).decode("utf-8")


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    generator = AcneHeatmapGenerator()

    dummy_image = np.zeros((512, 512, 3), dtype=np.uint8)

    dummy_detections = [
        {
            "bbox": [120, 140, 160, 185],
            "class_name": "papule",
            "confidence": 0.88,
            "facial_region": "left_cheek",
        },
        {
            "bbox": [280, 210, 335, 275],
            "class_name": "pustule",
            "confidence": 0.91,
            "facial_region": "right_cheek",
        },
        {
            "bbox": [220, 70, 250, 105],
            "class_name": "whitehead",
            "confidence": 0.76,
            "facial_region": "forehead",
        },
    ]

    result = generator.generate_fastapi_response(
        image=dummy_image,
        detections=dummy_detections,
        output_dir="outputs/acne_heatmap",
        include_base64_images=False,
    )

    print(result)
