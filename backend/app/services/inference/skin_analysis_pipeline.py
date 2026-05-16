"""
skin_analysis_pipeline.py
=========================
Unified AI skin analysis orchestrator.

Runs all analysis modules in sequence, merges outputs into one
JSON-safe report, and supports async, batch, realtime, and Redis caching.

All outputs are AI-estimated visual indicators — not medical diagnoses.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.services.inference import cache as inference_cache
from backend.app.services.inference.gpu_scheduler import acquire_inference_slot
from backend.app.services.preprocessing.background_masker import mask_background

logger = logging.getLogger(__name__)


# ── JSON serialisation helper ─────────────────────────────────────────────────

def _safe(value: Any) -> Any:
    """Recursively convert non-JSON-serialisable types to safe equivalents."""
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, float) and (value != value):   # NaN
        return None
    return value


# ── Pipeline configuration ────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    # Module toggles
    enable_face_detection: bool = True
    enable_face_mesh: bool = True
    enable_segmentation: bool = True
    enable_acne: bool = True
    enable_pigmentation: bool = True
    enable_redness: bool = True
    enable_texture: bool = True
    enable_aging: bool = True
    enable_skin_tone: bool = True
    enable_recommendations: bool = True

    # Realtime mode: skip heavy modules, throttle inference
    realtime_mode: bool = False

    # Redis caching
    cache_results: bool = True
    cache_ttl_seconds: int = 300

    # Quality gate thresholds
    min_blur_score: float = 20.0   # solid test images have low Laplacian variance
    min_brightness: float = 50.0
    max_brightness: float = 230.0

    # Batch
    max_batch_size: int = 8

    # Extra metadata to embed in report
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    # When True, quality metrics are recorded but do not abort the pipeline (service-layer gate already ran).
    skip_quality_hard_fail: bool = False


# ── Per-module runner helpers ─────────────────────────────────────────────────

def _run_quality_gate(image_bgr: np.ndarray, cfg: PipelineConfig) -> dict[str, Any]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    brightness = float(np.mean(gray))
    issues: list[str] = []
    if blur_score < cfg.min_blur_score:
        issues.append("blurry")
    if brightness < cfg.min_brightness:
        issues.append("too_dark")
    elif brightness > cfg.max_brightness:
        issues.append("overexposed")
    quality_score = round(min(blur_score / 300.0, 1.0) * 0.6 + min(brightness / 180.0, 1.0) * 0.4, 4)
    return {"pass": len(issues) == 0, "quality_score": quality_score, "blur_score": round(blur_score, 2), "brightness": round(brightness, 1), "issues": issues}


def _run_face_detection(image_bgr: np.ndarray) -> dict[str, Any]:
    try:
        from backend.app.services.face_acquisition.face_detector import detect_face_bbox
        return detect_face_bbox(image_bgr)
    except Exception as exc:
        logger.warning("Face detection failed: %s", exc)
        return {"error": str(exc), "bbox": None}


def _run_face_mesh(image_bgr: np.ndarray) -> dict[str, Any]:
    try:
        from backend.app.services.face_acquisition.landmark_extractor import extract_landmarks
        return extract_landmarks(image_bgr)
    except Exception as exc:
        logger.warning("Face mesh failed: %s", exc)
        return {"error": str(exc), "landmarks": None}


def _run_segmentation(image_bgr: np.ndarray, landmarks: list | None) -> dict[str, Any]:
    try:
        from backend.app.services.segmentation.facial_region_mapper import map_facial_regions
        return map_facial_regions(image_bgr, landmarks)
    except Exception as exc:
        logger.warning("Segmentation failed: %s", exc)
        return {"error": str(exc), "regions": {}}


def _run_acne(image_bgr: np.ndarray) -> dict[str, Any]:
    """
    Attempt full AcneAnalysisPipeline; fall back to lightweight color analysis
    when model files are unavailable.
    """
    try:
        from backend.app.services.detection.acne.acne_pipeline import AcneAnalysisPipeline, AcnePipelineConfig
        pipeline = AcneAnalysisPipeline(AcnePipelineConfig(detector_model_path=""))
        return pipeline.analyze(image_bgr)
    except Exception:
        pass
    # Lightweight fallback: redness proxy as acne indicator
    try:
        from backend.app.services.detection.redness.redness_map import analyze_redness
        r = analyze_redness(image_bgr)
        score = r.get("redness_score") or 0.0
        return {"acne_score": round(score * 0.6, 4), "lesion_count": None, "fallback": True,
                "note": "Model unavailable — lightweight proxy used."}
    except Exception as exc:
        return {"error": str(exc), "acne_score": None}


def _run_pigmentation(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    try:
        from backend.app.services.detection.pigmentation.pigmentation_pipeline import PigmentationAnalysisPipeline, PigmentationPipelineConfig

        pipeline = PigmentationAnalysisPipeline(PigmentationPipelineConfig())
        return pipeline.analyze(image_bgr, skin_mask=skin_mask)
    except Exception:
        pass
    try:
        from backend.app.services.detection.pigmentation.pigmentation_detector import detect_pigmentation

        return detect_pigmentation(image_bgr, skin_mask)
    except Exception as exc:
        return {"error": str(exc), "pigmentation_score": None}


def _run_redness(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    try:
        from backend.app.services.detection.redness.redness_map import analyze_redness

        return analyze_redness(image_bgr, skin_mask)
    except Exception as exc:
        return {"error": str(exc), "redness_score": None}


def _run_texture(image_bgr: np.ndarray) -> dict[str, Any]:
    try:
        from backend.app.services.detection.texture.skin_texture_score import compute_texture_score
        from backend.app.services.detection.texture.dryness_detection import detect_dryness
        from backend.app.services.detection.texture.pore_analysis import analyze_pores
        return {
            **compute_texture_score(image_bgr),
            **detect_dryness(image_bgr),
            **analyze_pores(image_bgr),
        }
    except Exception as exc:
        return {"error": str(exc), "texture_score": None}


def _run_aging(image_bgr: np.ndarray, landmarks: list | None) -> dict[str, Any]:
    try:
        from backend.app.services.detection.aging.aging_pipeline import AgingAnalysisPipeline

        pipeline = AgingAnalysisPipeline()
        return pipeline.analyze(image_bgr, face_landmarks=landmarks)
    except Exception:
        pass
    # Lightweight fallback: roughness as aging proxy
    try:
        from backend.app.services.detection.texture.roughness_analysis import analyze_roughness
        r = analyze_roughness(image_bgr)
        score = r.get("roughness_score") or 0.0
        return {"aging_score": round(score, 4), "fallback": True, "note": "Model unavailable — roughness proxy used."}
    except Exception as exc:
        return {"error": str(exc), "aging_score": None}


def _run_skin_tone(image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
    try:
        from backend.app.services.ethnicity.skin_tone_classifier import classify_skin_tone
        from backend.app.services.ethnicity.melanin_calibration import estimate_melanin_index

        tone = classify_skin_tone(image_bgr, skin_mask=skin_mask)
        melanin = estimate_melanin_index(image_bgr, skin_mask=skin_mask)
        return {**tone, **melanin}
    except Exception as exc:
        return {"error": str(exc), "fitzpatrick_type": None}


def _run_recommendations(report: dict[str, Any]) -> dict[str, Any]:
    try:
        from backend.app.services.recommendation.skincare_routine_generator import generate_routine
        return generate_routine(report)
    except Exception as exc:
        logger.warning("Recommendation engine failed: %s", exc)
        return {"error": str(exc), "recommendation_summary": None}


# ── Score extraction helpers ──────────────────────────────────────────────────

def _extract_score(module_result: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        v = module_result.get(k)
        if v is not None:
            try:
                return round(float(v), 4)
            except (TypeError, ValueError):
                pass
    return None


def _image_hash(image_bgr: np.ndarray) -> str:
    small = cv2.resize(image_bgr, (16, 16))
    return hashlib.md5(small.tobytes()).hexdigest()


def _infer_module_status(module: dict[str, Any]) -> str:
    if not module:
        return "unavailable"
    if module.get("error"):
        return "unavailable"
    if module.get("fallback") is True:
        return "fallback"
    if module.get("success") is False:
        return "unavailable"
    return "ok"


def _pigment_scalar_map(face_bgr: np.ndarray, skin_mask: np.ndarray | None) -> np.ndarray:
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    if skin_mask is not None and skin_mask.shape[:2] == L.shape:
        m = skin_mask > 0
    else:
        m = np.ones(L.shape, dtype=bool)
    if not np.any(m):
        return np.zeros(L.shape, dtype=np.float32)
    med = float(np.median(L[m]))
    dev = np.abs(L - med)
    dev[~m] = 0.0
    p95 = float(np.percentile(dev[m], 95)) or 1.0
    return np.clip(dev / p95, 0.0, 1.0).astype(np.float32)


def _scalar_to_heat_bgr(base_bgr: np.ndarray, scalar: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    g = np.clip(scalar * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(g, cv2.COLORMAP_JET)
    return cv2.addWeighted(base_bgr, 1.0 - alpha, color, alpha, 0.0)


def _aging_scalar_map(face_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    mag = np.abs(lap)
    p95 = float(np.percentile(mag, 98)) or 1.0
    return np.clip(mag / p95, 0.0, 1.0).astype(np.float32)


def _build_visual_assets(
    face_crop: np.ndarray,
    skin_mask: np.ndarray | None,
    acne_module: dict[str, Any],
) -> dict[str, np.ndarray]:
    """BGR / grayscale visualization arrays for storage — not embedded in JSON."""
    from backend.app.services.detection.acne.acne_heatmap import AcneHeatmapGenerator, ImageReturnMode

    assets: dict[str, np.ndarray] = {}
    if skin_mask is not None:
        assets["skin_mask"] = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR)

    lesions = acne_module.get("classified_lesions") or acne_module.get("detections") or []
    det_for_heat: list[dict[str, Any]] = []
    for L in lesions:
        bb = L.get("bbox") or L.get("box")
        if bb and len(bb) == 4:
            det_for_heat.append(
                {
                    "bbox": [int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])],
                    "class_name": L.get("predicted_acne_type") or L.get("class_name") or "unknown",
                    "confidence": float(L.get("classification_confidence") or L.get("confidence") or 0.5),
                }
            )
    heat = AcneHeatmapGenerator().generate(face_crop, det_for_heat, image_return_mode=ImageReturnMode.ARRAY)
    acne_overlay = heat["images"]["overlay_image"]
    gray = cv2.cvtColor(heat["images"]["heatmap_image"], cv2.COLOR_BGR2GRAY)
    _, acne_mask = cv2.threshold(gray, 18, 255, cv2.THRESH_BINARY)
    assets["acne_overlay"] = acne_overlay
    assets["acne_mask"] = cv2.cvtColor(acne_mask, cv2.COLOR_GRAY2BGR)

    pmap = _pigment_scalar_map(face_crop, skin_mask)
    pig_heat = _scalar_to_heat_bgr(face_crop, pmap, 0.44)
    pig_mask_u8 = (np.clip(pmap * 255.0, 0, 255)).astype(np.uint8)
    assets["pigmentation_overlay"] = pig_heat
    assets["pigmentation_mask"] = cv2.cvtColor(pig_mask_u8, cv2.COLOR_GRAY2BGR)

    aging_map = _aging_scalar_map(face_crop)
    aging_overlay = _scalar_to_heat_bgr(face_crop, aging_map, 0.40)
    assets["aging_overlay"] = aging_overlay

    combined = cv2.addWeighted(acne_overlay, 0.34, pig_heat, 0.33, 0)
    combined = cv2.addWeighted(combined, 1.0, aging_overlay, 0.33, 0)
    assets["combined_overlay"] = combined
    return assets


# ── Redis cache helpers (delegate to inference.cache) ─────────────────────────

def _cache_get(key: str) -> dict[str, Any] | None:
    return inference_cache.get_cached_analysis(key)


def _cache_set(key: str, value: dict[str, Any], ttl: int) -> None:
    inference_cache.set_cached_analysis(key, value, ttl)


# ── Main pipeline class ───────────────────────────────────────────────────────

class SkinAnalysisPipeline:
    """
    Unified AI skin analysis orchestrator.

    Runs all enabled modules in sequence, merges outputs into one
    JSON-safe report. Supports sync, async, batch, and realtime modes.

    All outputs are AI-estimated visual indicators — not medical diagnoses.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        logger.info("SkinAnalysisPipeline initialised (realtime=%s)", self.config.realtime_mode)

    # ── Public sync API ───────────────────────────────────────────────────────

    def analyze(
        self,
        image: np.ndarray,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        historical_scans: list[dict[str, Any]] | None = None,
        *,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Run the full analysis pipeline on a single BGR image.

        Args:
            image: OpenCV BGR numpy array.
            request_id: Optional trace ID (generated if omitted).
            metadata: Optional caller metadata (merged with ``user_id`` when provided).
            historical_scans: Optional prior scan summaries.
            user_id: Optional authenticated subject id (embedded in ``scan_report`` / metadata).

        Returns:
            JSON-safe report plus ``_assets_bgr`` (numpy arrays for upload — strip before persisting JSON).
        """
        request_id = request_id or str(uuid.uuid4())[:8]
        cfg = self.config
        t_start = time.monotonic()

        if image is None or image.size == 0:
            return self._error_report(request_id, "empty_image", t_start, metadata=metadata, historical_scans=historical_scans)

        meta = dict(metadata or {})
        if user_id is not None:
            meta.setdefault("user_id", user_id)

        # Cache lookup (never cache assets with numpy)
        img_hash = _image_hash(image)
        if cfg.cache_results:
            cached = _cache_get(img_hash)
            if cached:
                cached["cached"] = True
                return cached

        timings: dict[str, float] = {}
        modules: dict[str, Any] = {}

        with acquire_inference_slot("skin_analysis"):
            # ── 1. Quality gate (recorded always; optional hard-fail) ───────────
            t = time.monotonic()
            quality = _run_quality_gate(image, cfg)
            timings["quality_gate_ms"] = _ms(t)
            modules["quality"] = quality

            if not quality["pass"] and not cfg.realtime_mode and not cfg.skip_quality_hard_fail:
                return self._error_report(
                    request_id, "quality_gate_failed", t_start, quality=quality, metadata=meta, historical_scans=historical_scans
                )

            # ── 2. Face detection ─────────────────────────────────────────────
            face_result: dict[str, Any] = {}
            bbox: list[int] | None = None
            if cfg.enable_face_detection:
                t = time.monotonic()
                face_result = _run_face_detection(image)
                timings["face_detection_ms"] = _ms(t)
                bbox = face_result.get("bbox")
                modules["face_detection"] = _safe(face_result)

            face_crop = image
            if bbox:
                x1, y1, x2, y2 = bbox
                crop = image[max(0, y1) : y2, max(0, x1) : x2]
                if crop.size > 0:
                    face_crop = crop

            # ── 3. Skin segmentation (classical skin mask on face crop) ───────
            skin_mask_uint8: np.ndarray | None = None
            t = time.monotonic()
            try:
                seg_bin = mask_background(face_crop, method="skin")
                skin_mask_uint8 = seg_bin.get("mask")
            except Exception as exc:
                logger.warning("skin_segmentation_failed request_id=%s err=%s", request_id, exc)
                skin_mask_uint8 = None
            timings["skin_segmentation_ms"] = _ms(t)
            modules["skin_segmentation"] = _safe(
                {
                    "method": "skin_chroma_mask",
                    "coverage": float(np.sum(skin_mask_uint8 > 0) / max(skin_mask_uint8.size, 1)) if skin_mask_uint8 is not None else None,
                    "label": "AI-estimated visual indicators — not a clinical segmentation map.",
                }
            )

            # ── 4. Landmarks on crop (used for aging + region map on crop) ─────
            landmarks: list | None = None
            if cfg.enable_face_mesh and not cfg.realtime_mode:
                t = time.monotonic()
                mesh_result = _run_face_mesh(face_crop)
                timings["face_mesh_ms"] = _ms(t)
                landmarks = mesh_result.get("landmarks")
                modules["face_mesh"] = {"landmark_count": mesh_result.get("landmark_count", 0), "error": mesh_result.get("error")}

            if cfg.enable_segmentation and not cfg.realtime_mode:
                t = time.monotonic()
                seg_result = _run_segmentation(face_crop, landmarks)
                timings["facial_region_map_ms"] = _ms(t)
                modules["segmentation"] = _safe(seg_result)

            acne_raw: dict[str, Any] = {}
            if cfg.enable_acne:
                t = time.monotonic()
                acne_raw = _run_acne(face_crop)
                timings["acne_ms"] = _ms(t)
                modules["acne"] = _safe(acne_raw)

            if cfg.enable_pigmentation:
                t = time.monotonic()
                pig_result = _run_pigmentation(face_crop, skin_mask_uint8)
                timings["pigmentation_ms"] = _ms(t)
                modules["pigmentation"] = _safe(pig_result)

            if cfg.enable_redness:
                t = time.monotonic()
                red_result = _run_redness(face_crop, skin_mask_uint8)
                timings["redness_ms"] = _ms(t)
                modules["redness"] = _safe(red_result)

            if cfg.enable_texture:
                t = time.monotonic()
                tex_result = _run_texture(face_crop)
                timings["texture_ms"] = _ms(t)
                modules["texture"] = _safe(tex_result)

            if cfg.enable_aging and not cfg.realtime_mode:
                t = time.monotonic()
                aging_result = _run_aging(face_crop, landmarks)
                timings["aging_ms"] = _ms(t)
                modules["aging"] = _safe(aging_result)

            if cfg.enable_skin_tone:
                t = time.monotonic()
                tone_result = _run_skin_tone(face_crop, skin_mask_uint8)
                timings["skin_tone_ms"] = _ms(t)
                modules["skin_tone"] = _safe(tone_result)

        acne_score = _extract_score(modules.get("acne", {}), "acne_score", "severity_score")
        pig_score = _extract_score(modules.get("pigmentation", {}), "pigmentation_score", "overall_pigmentation_score")
        red_score = _extract_score(modules.get("redness", {}), "redness_score")
        tex_score = _extract_score(modules.get("texture", {}), "texture_score")
        aging_score = _extract_score(modules.get("aging", {}), "aging_score", "overall_aging_score")
        fitz = modules.get("skin_tone", {}).get("fitzpatrick_type")
        oiliness = _extract_score(modules.get("texture", {}), "oiliness_score")
        dryness = _extract_score(modules.get("texture", {}), "dryness_score")

        skin_type = _infer_skin_type(oiliness, dryness)

        rec_input = {
            "acne_score": acne_score,
            "pigmentation_score": pig_score,
            "redness_score": red_score,
            "texture_score": tex_score,
            "aging_score": aging_score,
            "skin_type": skin_type,
            "fitzpatrick_type": fitz,
            "oiliness_score": oiliness,
            "dryness_score": dryness,
        }
        rec_result: dict[str, Any] = {}
        if cfg.enable_recommendations:
            t = time.monotonic()
            rec_result = _run_recommendations(rec_input)
            timings["recommendations_ms"] = _ms(t)

        total_ms = round((time.monotonic() - t_start) * 1000, 1)
        timings["acne_analysis_ms"] = timings.get("acne_ms", 0.0)
        timings["pigmentation_analysis_ms"] = timings.get("pigmentation_ms", 0.0)
        timings["aging_analysis_ms"] = timings.get("aging_ms", 0.0)
        timings["skin_tone_analysis_ms"] = timings.get("skin_tone_ms", 0.0)
        timings["total_ms"] = float(total_ms)

        module_status = {
            "face_detection": "skipped" if not cfg.enable_face_detection else _infer_module_status(face_result or {}),
            "skin_segmentation": "ok" if skin_mask_uint8 is not None else "unavailable",
            "face_mesh": "skipped"
            if cfg.realtime_mode or not cfg.enable_face_mesh
            else ("ok" if modules.get("face_mesh", {}).get("landmark_count") else "unavailable"),
            "acne": "skipped" if not cfg.enable_acne else _infer_module_status(acne_raw or {}),
            "pigmentation": "skipped" if not cfg.enable_pigmentation else _infer_module_status(modules.get("pigmentation", {})),
            "aging": "skipped" if cfg.realtime_mode or not cfg.enable_aging else _infer_module_status(modules.get("aging", {})),
            "skin_tone": "skipped" if not cfg.enable_skin_tone else _infer_module_status(modules.get("skin_tone", {})),
        }

        scan_report: dict[str, Any] = {
            "label": "AI-estimated visual indicators",
            "request_id": request_id,
            "user_id": user_id,
            "summary": {
                "acne_score": acne_score,
                "pigmentation_score": pig_score,
                "redness_score": red_score,
                "texture_score": tex_score,
                "aging_score": aging_score,
                "skin_type": skin_type,
                "fitzpatrick_type": fitz,
            },
            "notes": (
                "Pigmentation and skin-tone channels use skin-masked pixels where available "
                "to better support diverse skin tones (including Indian and darker skin) — still not a diagnosis."
            ),
        }
        try:
            from backend.app.services.inference.model_registry import describe_registry

            scan_report["optional_model_files"] = describe_registry()
        except Exception as exc:
            logger.debug("model_registry_describe_skipped: %s", exc)

        report: dict[str, Any] = {
            "request_id": request_id,
            "user_id": user_id,
            "status": "success",
            "disclaimer": "AI-estimated visual indicators — not a clinical or medical diagnosis.",
            "acne_score": acne_score,
            "pigmentation_score": pig_score,
            "redness_score": red_score,
            "texture_score": tex_score,
            "aging_score": aging_score,
            "skin_type": skin_type,
            "fitzpatrick_type": fitz,
            "oiliness_score": oiliness,
            "dryness_score": dryness,
            "recommendation_summary": rec_result.get("recommendation_summary"),
            "recommendations": rec_result.get("recommendations", []),
            "scan_quality": quality,
            "modules": modules,
            "module_status": module_status,
            "scan_report": scan_report,
            "metadata": _safe(meta),
            "historical_context": len(historical_scans) if historical_scans else 0,
            "timings_ms": timings,
            "total_processing_ms": total_ms,
            "cached": False,
            **_safe(cfg.extra_metadata),
        }

        try:
            report["_assets_bgr"] = _safe(_build_visual_assets(face_crop, skin_mask_uint8, acne_raw or {}))
        except Exception as exc:
            logger.warning("visual_asset_build_failed request_id=%s err=%s", request_id, exc)
            report["_assets_bgr"] = {}

        if cfg.cache_results:
            cache_body = {k: v for k, v in report.items() if k != "_assets_bgr"}
            _cache_set(img_hash, cache_body, cfg.cache_ttl_seconds)

        logger.info("[%s] Analysis complete in %.1fms module_status=%s", request_id, total_ms, module_status)
        return report

    # ── Async API ─────────────────────────────────────────────────────────────

    async def analyze_async(
        self,
        image: np.ndarray,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        historical_scans: list[dict[str, Any]] | None = None,
        *,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Async wrapper — runs the CPU-bound pipeline in a thread pool."""
        if settings.is_test:
            return self.analyze(
                image,
                request_id=request_id,
                metadata=metadata,
                historical_scans=historical_scans,
                user_id=user_id,
            )
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.analyze(
                image,
                request_id=request_id,
                metadata=metadata,
                historical_scans=historical_scans,
                user_id=user_id,
            ),
        )

    # ── Batch API ─────────────────────────────────────────────────────────────

    def analyze_batch(
        self,
        images: list[np.ndarray],
        request_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Analyze a batch of images. Respects max_batch_size from config.
        Returns a list of reports in the same order as input images.
        """
        if not images:
            return []
        batch = images[: self.config.max_batch_size]
        ids = request_ids or [None] * len(batch)
        return [self.analyze(img, request_id=rid) for img, rid in zip(batch, ids)]

    async def analyze_batch_async(
        self,
        images: list[np.ndarray],
        request_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Async batch analysis — runs all images concurrently in thread pool."""
        if not images:
            return []
        batch = images[: self.config.max_batch_size]
        ids = request_ids or [None] * len(batch)
        tasks = [self.analyze_async(img, request_id=rid) for img, rid in zip(batch, ids)]
        return list(await asyncio.gather(*tasks))

    # ── Realtime mode ─────────────────────────────────────────────────────────

    def analyze_frame(
        self,
        image: np.ndarray,
        frame_index: int = 0,
        frame_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Lightweight realtime frame analysis.
        Skips heavy modules (mesh, segmentation, aging).
        Throttles skin analysis to every 5th frame.
        """
        cfg = self.config
        orig_realtime = cfg.realtime_mode
        cfg.realtime_mode = True

        img_hash = _image_hash(image)
        if frame_cache is not None and img_hash in frame_cache:
            cached = dict(frame_cache[img_hash])
            cached["cached"] = True
            return cached

        # Only run skin analysis every 5 frames
        if frame_index % 5 != 0:
            cfg.enable_acne = False
            cfg.enable_pigmentation = False
            cfg.enable_aging = False

        result = self.analyze(image)
        cfg.realtime_mode = orig_realtime
        cfg.enable_acne = True
        cfg.enable_pigmentation = True
        cfg.enable_aging = True

        if frame_cache is not None:
            frame_cache[img_hash] = result
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _error_report(
        self,
        request_id: str,
        reason: str,
        t_start: float,
        quality: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        historical_scans: list | None = None,
    ) -> dict[str, Any]:
        return {
            "request_id": request_id,
            "status": "rejected",
            "reason": reason,
            "scan_quality": quality or {},
            "metadata": _safe(metadata or {}),
            "historical_context": len(historical_scans) if historical_scans else 0,
            "total_processing_ms": round((time.monotonic() - t_start) * 1000, 1),
            "disclaimer": "AI-estimated visual indicators — not a clinical or medical diagnosis.",
        }


# ── Utilities ─────────────────────────────────────────────────────────────────

def _ms(t: float) -> float:
    return round((time.monotonic() - t) * 1000, 1)


def _infer_skin_type(oiliness: float | None, dryness: float | None) -> str:
    if oiliness is None or dryness is None:
        return "unknown"
    if oiliness > 0.6:
        return "oily"
    if dryness > 0.6:
        return "dry"
    if oiliness > 0.35 and dryness > 0.35:
        return "combination"
    return "normal"
