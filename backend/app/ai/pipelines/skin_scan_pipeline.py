"""Finalized end-to-end skin scan orchestration for GlowUp."""
from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from backend.app.ai.analysis.acne_analysis import AcneAnalysis
from backend.app.ai.analysis.dryness_analysis import DrynessAnalysis
from backend.app.ai.analysis.melasma_analysis import MelasmaAnalysis
from backend.app.ai.analysis.oiliness_analysis import OilinessAnalysis
from backend.app.ai.analysis.pigmentation_analysis import PigmentationAnalysis
from backend.app.ai.analysis.pih_analysis import PIHAnalysis
from backend.app.ai.analysis.pore_analysis import PoreAnalysis
from backend.app.ai.analysis.redness_analysis import RednessAnalysis
from backend.app.ai.analysis.uv_damage_analysis import UVDamageAnalysis
from backend.app.ai.analysis.wrinkle_analysis import WrinkleAnalysis
from backend.app.ai.classifiers.routine_ranker import RoutineRanker
from backend.app.ai.classifiers.skin_tone_classifier import SkinToneClassifier
from backend.app.ai.classifiers.skin_type_lightgbm import SkinTypeLightGBM
from backend.app.ai.config import model_paths
from backend.app.ai.features.skin_type_features import extract_skin_type_features_from_bgr
from backend.app.ai.inference.pipeline_result_types import DISCLAIMER
from backend.app.ai.models.face.mediapipe_face_detector import MediaPipeFaceDetector
from backend.app.ai.models.face.mediapipe_face_mesh import MediaPipeFaceMesh
from backend.app.ai.pipelines.full_segmentation_pipeline import FullSegmentationPipeline
from backend.app.ai.quality.image_quality import evaluate_image_quality
from backend.app.ai.recommendations import SkincareRecommender
from backend.app.ai.utils.json_utils import json_safe
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("skin_scan_pipeline")

REPORT_STATUS_OK = "ok"
REPORT_STATUS_PARTIAL = "partial"
REPORT_STATUS_MODEL_NOT_AVAILABLE = "model_not_available"
REPORT_STATUS_INSUFFICIENT_QUALITY = "insufficient_quality"
_REPORT_STATUS_VALUES = {
    REPORT_STATUS_OK,
    REPORT_STATUS_PARTIAL,
    REPORT_STATUS_MODEL_NOT_AVAILABLE,
    REPORT_STATUS_INSUFFICIENT_QUALITY,
}


class SkinScanPipeline:
    """Runs the finalized model stack and returns JSON-safe visual indicators."""

    def __init__(self) -> None:
        self.face_detector = MediaPipeFaceDetector()
        self.face_mesh = MediaPipeFaceMesh()
        self.segmentation = FullSegmentationPipeline()
        self.acne = AcneAnalysis()
        self.pigmentation = PigmentationAnalysis()
        self.pih = PIHAnalysis()
        self.melasma = MelasmaAnalysis()
        self.uv = UVDamageAnalysis()
        self.wrinkle = WrinkleAnalysis()
        self.pore = PoreAnalysis()
        self.oiliness = OilinessAnalysis()
        self.dryness = DrynessAnalysis()
        self.redness = RednessAnalysis()
        self.tone = SkinToneClassifier()
        self.skin_type = SkinTypeLightGBM()
        self.routine_ranker = RoutineRanker()
        self.skincare_recommender = SkincareRecommender()

    def analyze(
        self,
        image: np.ndarray,
        user_id: str | None = None,
        scan_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        sid = self._safe_scan_id(scan_id or meta.get("scan_id") or str(uuid.uuid4()))
        scan_dir = model_paths.generated_scans_dir(sid)
        request_id = str(meta.get("request_id") or sid)

        face = self.face_detector.detect(image)
        quality = evaluate_image_quality(
            image,
            face_detection={
                "bbox": face.get("bbox"),
                "confidence": face.get("confidence"),
                "method": face.get("method"),
                "multi_face": face.get("multi_face"),
                "side_face_likely": face.get("side_face_likely"),
                "error": face.get("error"),
                "debug": face.get("debug"),
            },
        )
        if meta.get("allow_no_face") and quality.get("level") == "fail":
            reasons = set(quality.get("reason_codes") or [])
            if reasons and reasons <= {"face_not_visible", "low_face_confidence"}:
                quality = {
                    **quality,
                    "level": "warning",
                    "passed": True,
                    "reason_codes": ["face_not_visible_bypassed_for_local_test"],
                }
        if not quality.get("passed"):
            return json_safe(self._quality_rejection(sid, request_id, user_id, quality, face, t0))

        bbox = face.get("bbox")
        landmarks = self.face_mesh.landmarks(image, bbox)
        segmentation = self.segmentation.run(image, bbox, landmarks, scan_dir)
        clean_skin_mask = segmentation["masks"]["clean_skin_mask"]
        region_masks = segmentation["region_masks"]

        acne_report = self.acne.run(image, clean_skin_mask, region_masks, scan_dir)
        pigmentation_report = self.pigmentation.run(image, clean_skin_mask, region_masks, scan_dir)
        pih_report = self.pih.run(image, clean_skin_mask, region_masks, scan_dir)
        melasma_report = self.melasma.run(image, clean_skin_mask, region_masks, scan_dir)
        uv_report = self.uv.run(image, clean_skin_mask, region_masks, scan_dir)
        wrinkle_report = self.wrinkle.run(image, clean_skin_mask, region_masks, scan_dir)
        pore_report = self.pore.run(image, clean_skin_mask, region_masks, scan_dir)
        oiliness_report = self.oiliness.run(image, clean_skin_mask, region_masks, scan_dir)
        dryness_report = self.dryness.run(image, clean_skin_mask, region_masks, scan_dir)
        redness_report = self.redness.run(image, clean_skin_mask, region_masks, scan_dir)
        skin_tone_report = self.tone.predict(image, clean_skin_mask)
        skin_type_features = extract_skin_type_features_from_bgr(image)
        skin_type_features.update(
            {
                "shine_area_ratio": float(oiliness_report.get("shine_area_ratio") or skin_type_features.get("shine_area_ratio") or 0.0),
                "roughness_area_ratio": float(dryness_report.get("roughness_area_ratio") or 0.0),
                "redness_area_ratio": float(redness_report.get("redness_area_ratio") or 0.0),
                "pigmentation_area_ratio": float(pigmentation_report.get("affected_area_ratio") or 0.0),
            }
        )
        skin_type_report = self.skin_type.predict(skin_type_features)

        reports = {
            "acne_report": acne_report,
            "pigmentation_report": self._without_private(pigmentation_report),
            "pih_report": self._without_private(pih_report),
            "melasma_report": self._without_private(melasma_report),
            "uv_damage_visual_report": uv_report,
            "wrinkle_report": self._without_private(wrinkle_report),
            "pore_report": self._without_private(pore_report),
            "oiliness_report": self._without_private(oiliness_report),
            "dryness_report": self._without_private(dryness_report),
            "redness_report": self._without_private(redness_report),
            "skin_tone_report": skin_tone_report,
            "skin_type_report": skin_type_report,
        }
        reports = self._finalize_report_sections(reports)
        ranked_routine = self.routine_ranker.rank(reports)
        masks = self._collect_mask_urls(segmentation, reports)
        heatmaps = self._collect_heatmap_urls(reports)
        analysis = self._analysis_summary(reports, quality)
        overall_score = self._overall_score(analysis)
        overall_label = self._overall_label(overall_score)
        overall_summary = self._overall_summary(analysis, overall_score)
        recommendation_payload = self._recommendation_payload(
            analysis=analysis,
            quality=quality,
            face=face,
            metadata=meta,
        )
        recommendation_payload["recommendations"] = self._direct_recommendations(analysis, recommendation_payload.get("recommendations", []))
        facial_regions = {
            name: {"mask_url": segmentation["mask_urls"].get(f"{name}_mask"), "shape": list(mask.shape)}
            for name, mask in region_masks.items()
        }

        out: dict[str, Any] = {
            "success": True,
            "scan_id": sid,
            "request_id": request_id,
            "status": "success",
            "scan_type": str(meta.get("scan_type") or "single_photo"),
            "report_status": self._overall_status(reports, segmentation),
            "summary": overall_summary,
            "overall_score": overall_score,
            "overall_label": overall_label,
            "analysis": analysis,
            "image_quality": quality,
            "face_detection": face,
            "skin_mask_quality": segmentation["skin_mask_quality"],
            "facial_regions": facial_regions,
            **reports,
            "recommended_next_steps": ranked_routine,
            "recommendations": recommendation_payload.get("recommendations", []),
            "routine": recommendation_payload.get("routine", {"morning": [], "night": [], "weekly": []}),
            "ingredient_guidance": recommendation_payload.get("ingredient_guidance", {}),
            "recommendation_status": recommendation_payload.get("recommendation_status", "failed"),
            **(
                {"recommendation_error": recommendation_payload["recommendation_error"]}
                if recommendation_payload.get("recommendation_error")
                else {}
            ),
            "recommendation_disclaimer": recommendation_payload.get("disclaimer"),
            "disclaimer": "AI-estimated visual indicators only. Not a medical diagnosis.",
            "masks": masks,
            "heatmaps": heatmaps,
            "module_status": self._module_status(reports, segmentation),
            "timings_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 2)},
            "user_id": user_id,
        }

        # Backward-compatible aliases used by existing clients/tests.
        out.update(
            {
                "quality": quality,
                "face": {"bbox": bbox, "landmarks": landmarks, "regions": facial_regions, **face},
                "skin": {
                    **segmentation["skin_segmenter"],
                    "mask_path": masks.get("skin_mask"),
                    "model_status": self._legacy_model_status(segmentation["skin_segmenter"].get("model_status")),
                },
                "acne": {
                    **acne_report,
                    "method": "classical_cv_fallback" if (acne_report.get("model_status") or {}).get("status") == "model_not_available" else acne_report.get("method"),
                    "model_status": self._legacy_model_status((acne_report.get("model_status") or {}).get("status")),
                },
                "acne_analysis": analysis["acne"],
                "pigmentation": {
                    **reports["pigmentation_report"],
                    "method": "classical_cv_fallback"
                    if (reports["pigmentation_report"].get("model_status") or {}).get("status") == "model_not_available"
                    else reports["pigmentation_report"].get("method"),
                },
                "pigmentation_analysis": analysis["pigmentation"],
                "oiliness": analysis["oiliness"],
                "dryness": analysis["dryness"],
                "redness": analysis["redness"],
                "pores": analysis["pores"],
                "aging": reports["wrinkle_report"],
                "aging_analysis": analysis["aging"],
                "skin_tone": {**skin_tone_report, "method": "classical_cv_fallback"},
                "skin_tone_analysis": analysis["skin_tone"],
                "structured_summary": self._summary(reports),
                "assets": {
                    "skin_mask_url": masks.get("skin_mask"),
                    "acne_heatmap_url": heatmaps.get("acne_heatmap"),
                    "pigmentation_heatmap_url": heatmaps.get("pigmentation_heatmap"),
                    "aging_overlay_url": heatmaps.get("wrinkle_line_heatmap"),
                },
            }
        )
        logger.info("skin_scan_done scan_id=%s status=%s", sid, out["status"])
        return json_safe(out)

    @staticmethod
    def _safe_scan_id(raw: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(raw))
        return (cleaned[:64] or uuid.uuid4().hex)

    @staticmethod
    def _without_private(report: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in report.items() if not k.startswith("_")}

    @classmethod
    def _finalize_report_sections(cls, reports: dict[str, Any]) -> dict[str, Any]:
        return {
            key: cls._finalize_report_section(key, report) if isinstance(report, dict) else report
            for key, report in reports.items()
        }

    @staticmethod
    def _finalize_report_section(section_key: str, report: dict[str, Any]) -> dict[str, Any]:
        out = dict(report)
        report_status = _section_report_status(section_key, out)
        out.setdefault("report_status", report_status)
        out.setdefault("explanation", _section_explanation(section_key, out, report_status))
        out.setdefault("disclaimer", "AI-estimated visual indicators; not a medical diagnosis. Consult a dermatologist for medical concerns.")
        out.setdefault("result_type", _section_result_type(section_key, out, report_status))
        return out

    @staticmethod
    def _legacy_model_status(status: Any) -> Any:
        return "model_not_loaded" if status == "model_not_available" else status

    @staticmethod
    def _collect_mask_urls(segmentation: dict[str, Any], reports: dict[str, Any]) -> dict[str, Any]:
        masks = {
            key: SkinScanPipeline._public_storage_url(value)
            for key, value in dict(segmentation["mask_urls"]).items()
        }
        masks["exclusion_masks"] = {
            key: SkinScanPipeline._public_storage_url(value)
            for key, value in dict(segmentation["exclusion_mask_urls"]).items()
        }
        for key, report in reports.items():
            if isinstance(report, dict) and report.get("mask_url"):
                name = key.removesuffix("_report")
                masks[f"{name}_mask"] = SkinScanPipeline._public_storage_url(report["mask_url"])
        return masks

    @staticmethod
    def _collect_heatmap_urls(reports: dict[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, report in reports.items():
            if isinstance(report, dict) and report.get("heatmap_url"):
                name = key.removesuffix("_report")
                public_url = SkinScanPipeline._public_storage_url(report["heatmap_url"])
                if public_url:
                    out[f"{name}_heatmap"] = public_url
        return out

    @staticmethod
    def _public_storage_url(value: Any) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        if value.startswith("/backend/storage/"):
            return value.replace("/backend/storage/", "/storage/", 1)
        return value

    @classmethod
    def _analysis_summary(cls, reports: dict[str, Any], quality: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "acne": cls._analysis_section("acne", reports.get("acne_report")),
            "pigmentation": cls._analysis_section("pigmentation", reports.get("pigmentation_report")),
            "oiliness": cls._analysis_section("oiliness", reports.get("oiliness_report")),
            "dryness": cls._analysis_section("dryness", reports.get("dryness_report")),
            "redness": cls._analysis_section("redness", reports.get("redness_report")),
            "pores": cls._analysis_section("pores", reports.get("pore_report")),
            "aging": cls._analysis_section("aging", reports.get("wrinkle_report")),
            "skin_tone": cls._analysis_section("skin_tone", reports.get("skin_tone_report")),
            "image_quality": cls._analysis_section("image_quality", quality or {}),
        }

    @classmethod
    def _analysis_section(cls, key: str, raw: Any) -> dict[str, Any]:
        report = raw if isinstance(raw, dict) else {}
        score = cls._section_score(key, report)
        confidence = cls._section_confidence(key, report)
        if key == "aging" and score is not None:
            method = str(report.get("method") or report.get("status") or "")
            if "opencv" in method and confidence < 0.65:
                score = min(score, 65.0)
            if not report.get("region_scores"):
                score = min(score, 55.0)
        severity = cls._severity_from_score(score)
        status = cls._normalized_status(report, score)
        if key == "skin_tone":
            details = cls._section_details(key, report)
            return {
                "status": status,
                "score": None,
                "ita": report.get("ita"),
                "monk_tone_estimate": report.get("monk_tone_estimate"),
                "fitzpatrick_estimate": report.get("fitzpatrick_estimate"),
                "confidence": confidence,
                "method": cls._section_method(key, report),
                "summary": cls._section_summary(key, report, score),
                "regions": report.get("region_scores") or {},
                "details": details,
                "debug": details,
            }
        details = cls._section_details(key, report)
        return {
            "status": status,
            "score": score,
            "severity": severity,
            "confidence": confidence,
            "method": cls._section_method(key, report),
            "summary": cls._section_summary(key, report, score),
            "lesion_count_estimate": report.get("lesion_count_estimate") if key == "acne" else None,
            "regions": report.get("regions") or report.get("region_scores") or {},
            "details": details,
            "debug": details,
        }

    @staticmethod
    def _section_score(key: str, report: dict[str, Any]) -> float | None:
        if key == "acne":
            if report.get("score") is not None:
                raw_score = report.get("score")
            elif report.get("lesion_like_count") is not None:
                count = int(report.get("lesion_like_count") or 0)
                raw_score = min(100.0, count * 8.0)
            elif report.get("status") == "model_not_available":
                return None
            else:
                raw_score = 0
        elif key == "pigmentation":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("affected_area_ratio")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 360.0)
        elif key == "oiliness":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("shine_area_ratio")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 520.0)
        elif key == "dryness":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("roughness_area_ratio")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 430.0)
        elif key == "redness":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("redness_area_ratio")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 420.0)
        elif key == "pores":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("visibility_area_ratio")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 390.0)
        elif key == "aging":
            raw_score = report.get("score")
            if raw_score is None:
                raw_score = report.get("line_density")
                if raw_score is not None:
                    raw_score = min(100.0, float(raw_score) * 520.0)
            if raw_score is None:
                raw_score = report.get("roughness_score")
        elif key == "skin_tone":
            return None
        elif key == "image_quality":
            scores = report.get("scores") if isinstance(report.get("scores"), dict) else {}
            raw_score = scores.get("blur_0_100") or report.get("quality_score") or (100 if report.get("passed") else 35)
        else:
            raw_score = report.get("score") or report.get("confidence")
        if raw_score is None:
            return None
        try:
            value = float(raw_score)
        except (TypeError, ValueError):
            return None
        if 0.0 <= value <= 1.0:
            value *= 100.0
        return round(max(0.0, min(100.0, value)), 2)

    @staticmethod
    def _section_confidence(key: str, report: dict[str, Any]) -> float:
        raw = report.get("confidence")
        if raw is None:
            if key == "acne" and report.get("score") == 0:
                return 0.85
            if key == "image_quality":
                return 0.9 if report.get("passed") else 0.45
            return 0.5
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 0.5
        if value > 1.0:
            value /= 100.0
        return round(max(0.0, min(1.0, value)), 4)

    @staticmethod
    def _severity_from_score(score: float | None) -> str:
        if score is None:
            return "not_available"
        if score <= 10:
            return "none"
        if score <= 35:
            return "mild"
        if score <= 65:
            return "moderate"
        return "high"

    @staticmethod
    def _normalized_status(report: dict[str, Any], score: float | None) -> str:
        raw_status = str(report.get("status") or "")
        if raw_status in {"failed", "error", "insufficient_skin_area"}:
            return "failed" if raw_status != "insufficient_skin_area" else "not_available"
        if raw_status == "model_not_available" and score is None:
            return "not_available"
        return "success" if score is not None or report else "not_available"

    @staticmethod
    def _section_method(key: str, report: dict[str, Any]) -> str:
        method = str(report.get("method") or report.get("status") or "not_available")
        if key == "pigmentation" and "unet" in method.lower():
            model_status = report.get("model_status") if isinstance(report.get("model_status"), dict) else {}
            if model_status.get("status") == "model_not_available":
                return "heuristic_lab_analysis"
        if key in {"oiliness", "redness"} and method == "not_available":
            return "heuristic_hsv_lab_analysis"
        if key in {"dryness", "pores", "aging"} and method == "not_available":
            return "opencv_texture_analysis"
        return method

    @staticmethod
    def _section_summary(key: str, report: dict[str, Any], score: float | None) -> str:
        existing = report.get("summary") or report.get("explanation") or report.get("message")
        if isinstance(existing, str) and existing.strip():
            return existing.strip()
        status = str(report.get("status") or "")
        method = str(report.get("method") or "heuristic analysis")
        if key == "acne":
            count = int(report.get("lesion_count_estimate") or report.get("lesion_like_count") or report.get("lesion_count") or 0)
            if score is None:
                return (
                    "Acne-like visual indicators were not available because the acne detector could not run "
                    "and no reliable fallback region was available."
                )
            if score <= 10:
                return "No strong acne-like visual indicators detected."
            return f"{SkinScanPipeline._severity_from_score(score).title()} acne-like visual indicators detected from {count} spot-like regions."
        if key == "skin_tone":
            fitz = report.get("fitzpatrick_estimate")
            undertone = report.get("undertone")
            if fitz and undertone:
                return (
                    f"Backend returned a calibrated color estimate: Fitzpatrick range {fitz}, "
                    f"{undertone} undertone. This is a visual estimate, not a medical diagnosis."
                )
            return "Backend returned a calibrated color estimate. This is a visual estimate, not a medical diagnosis."
        if key == "pigmentation":
            if score is not None:
                return f"{SkinScanPipeline._severity_from_score(score).title()} pigmentation/PIH-like contrast estimated from clean skin regions."
            return (
                "Pigmentation-like visual indicators were estimated using LAB color analysis "
                "and available segmentation heuristics; this is not a medical diagnosis."
            )
        if key == "oiliness":
            return f"{SkinScanPipeline._severity_from_score(score).title()} oiliness-like shine estimated around visible facial skin regions."
        if key == "dryness":
            return f"{SkinScanPipeline._severity_from_score(score).title()} dryness/barrier-like texture estimated from visible facial skin regions."
        if key == "redness":
            return f"{SkinScanPipeline._severity_from_score(score).title()} redness-like color excess estimated from visible facial skin regions."
        if key == "pores":
            return f"{SkinScanPipeline._severity_from_score(score).title()} pore/texture visibility estimated from cheek and nose skin texture."
        if key == "aging":
            if score is not None:
                return f"{SkinScanPipeline._severity_from_score(score).title()} fine-line/texture indicators estimated from valid facial skin regions."
            return (
                "Fine-line and wrinkle-like visual indicators were estimated using OpenCV line "
                "and texture analysis; this is not a medical diagnosis."
            )
        return f"Backend completed {key} analysis with status {status or 'unknown'}."

    @staticmethod
    def _section_details(key: str, report: dict[str, Any]) -> dict[str, Any]:
        detail_keys = {
            "acne": ("detections", "lesion_like_count", "lesion_count_estimate", "regions", "model_status", "refinement_status"),
            "pigmentation": ("affected_area_ratio", "region_scores", "model_status"),
            "oiliness": ("shine_area_ratio", "region_scores"),
            "dryness": ("roughness_area_ratio", "region_scores"),
            "redness": ("redness_area_ratio", "region_scores"),
            "pores": ("visibility_area_ratio", "region_scores"),
            "aging": ("affected_area_ratio", "line_density", "region_scores", "model_status"),
            "skin_tone": ("ita", "monk_tone_estimate", "fitzpatrick_estimate", "undertone", "features"),
            "image_quality": ("scores", "reason_codes", "warnings"),
        }.get(key, ())
        return {name: report.get(name) for name in detail_keys if name in report}

    @staticmethod
    def _overall_score(analysis: dict[str, Any]) -> float | None:
        weights = {
            "acne": 0.20,
            "pigmentation": 0.18,
            "redness": 0.14,
            "dryness": 0.12,
            "oiliness": 0.12,
            "pores": 0.10,
            "aging": 0.10,
            "image_quality": 0.04,
        }
        total = 0.0
        used_weight = 0.0
        for key, weight in weights.items():
            section = analysis.get(key)
            if not isinstance(section, dict) or not isinstance(section.get("score"), int | float):
                continue
            severity_score = float(section["score"])
            contribution = severity_score if key == "image_quality" else 100.0 - severity_score
            total += contribution * weight
            used_weight += weight
        if used_weight <= 0:
            return None
        return round(total / used_weight, 2)

    @staticmethod
    def _overall_label(overall_score: float | None) -> str:
        if overall_score is None:
            return "Not available"
        if overall_score >= 90:
            return "Excellent"
        if overall_score >= 75:
            return "Good"
        if overall_score >= 55:
            return "Moderate"
        if overall_score >= 35:
            return "Needs Attention"
        return "Poor"

    @staticmethod
    def _overall_summary(analysis: dict[str, Any], overall_score: float | None) -> str:
        completed = [
            name
            for name, section in analysis.items()
            if isinstance(section, dict) and section.get("status") not in {None, "not_available"}
        ]
        score_text = "No overall numeric score was produced." if overall_score is None else f"Overall visual-indicator score is {overall_score}."
        return (
            f"{score_text} Completed sections: {', '.join(completed) if completed else 'none'}. "
            "All outputs are AI-estimated visual indicators only and not a medical diagnosis."
        )

    def _recommendation_payload(
        self,
        *,
        analysis: dict[str, Any],
        quality: dict[str, Any],
        face: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            return self.skincare_recommender.recommend(
                {
                    "acne": analysis.get("acne", {}),
                    "pigmentation": analysis.get("pigmentation", {}),
                    "aging": analysis.get("aging", {}),
                    "skin_tone": analysis.get("skin_tone", {}),
                    "image_quality": quality,
                    "face": face,
                    "user_profile": metadata.get("user_profile") or metadata.get("profile"),
                    "climate": metadata.get("climate") or metadata.get("location_climate") or "Indian climate",
                }
            )
        except Exception:
            logger.exception("skincare_recommendation_failed")
            return {
                "recommendation_status": "failed",
                "recommendations": [],
                "routine": {"morning": [], "night": [], "weekly": []},
                "ingredient_guidance": {"helpful": [], "use_with_caution": [], "avoid_for_now": []},
                "recommendation_error": "recommendation_generation_failed",
                "disclaimer": "AI-estimated skincare guidance only. Not a medical diagnosis.",
            }

    @staticmethod
    def _direct_recommendations(analysis: dict[str, Any], existing: Any) -> list[Any]:
        out: list[Any] = []
        existing_titles: set[str] = set()
        if isinstance(existing, list):
            for item in existing:
                if isinstance(item, dict):
                    out.append(item)
                    title = str(item.get("title") or "").strip().lower()
                    if title:
                        existing_titles.add(title)
                elif str(item).strip():
                    out.append(SkinScanPipeline._recommendation_card("general", str(item).strip(), str(item).strip(), priority="medium"))

        def score(name: str) -> float:
            section = analysis.get(name)
            return float(section.get("score") or 0.0) if isinstance(section, dict) else 0.0

        def add(card_id: str, title: str, why: str, *, priority: str = "medium") -> None:
            if title.lower() in existing_titles:
                return
            out.append(SkinScanPipeline._recommendation_card(card_id, title, why, priority=priority))
            existing_titles.add(title.lower())

        if score("acne") > 35:
            add("acne_support", "Use acne-conscious basics", "Acne-like visual indicators are elevated; use a gentle cleanser and non-comedogenic moisturizer.", priority="high")
        if score("pigmentation") > 35:
            add("tone_support", "Prioritize sunscreen for uneven tone", "Pigmentation-like contrast is elevated; daily sunscreen helps reduce visible tone worsening.", priority="high")
        if score("oiliness") > 35:
            add("oiliness_support", "Use lightweight layers", "Oiliness-like shine is elevated; lighter gel textures may feel better than heavy occlusive layers.")
        if score("dryness") > 35:
            add("barrier_support", "Support the skin barrier", "Dryness/barrier-like texture is elevated; humectants and barrier-support moisturizers may help comfort.")
        if score("redness") > 25:
            add("redness_support", "Keep products fragrance-free", "Redness-like visual indicators are elevated; avoid fragrance, essential oils, and harsh acids if they irritate.")
        if score("aging") > 35:
            add("fine_line_support", "Prioritize sunscreen and hydration", "Fine-line/texture indicators are elevated; sunscreen and hydration are low-risk foundations.")
        if not out:
            out.append(SkinScanPipeline._recommendation_card("simple_routine", "Maintain a simple routine", "No single visual indicator dominated this scan; keep cleanser, moisturizer, and sunscreen consistent."))
        return out[:8]

    @staticmethod
    def _recommendation_card(card_id: str, title: str, why: str, *, priority: str = "medium") -> dict[str, Any]:
        return {
            "id": card_id,
            "title": title,
            "category": "skin_scan",
            "priority": priority,
            "when": "daily",
            "why": why,
            "safety_note": "AI-estimated skincare guidance only. Not a medical diagnosis.",
            "avoid_if": "Stop or simplify if irritation occurs; consult a dermatologist for medical concerns.",
        }

    @staticmethod
    def _module_status(reports: dict[str, Any], segmentation: dict[str, Any]) -> dict[str, Any]:
        status = {
            "face_parsing": segmentation["face_parser"].get("model_status"),
            "skin_segmentation": segmentation["skin_segmenter"].get("model_status"),
        }
        for key, report in reports.items():
            if isinstance(report, dict):
                status[key.removesuffix("_report")] = report.get("status")
        return status

    @staticmethod
    def _overall_status(reports: dict[str, Any], segmentation: dict[str, Any]) -> str:
        statuses = [str(v.get("status")) for v in reports.values() if isinstance(v, dict)]
        model_missing = any("model_not_available" in s for s in statuses)
        if segmentation["skin_mask_quality"].get("status") == "empty":
            return "partial"
        return "partial" if model_missing else "success"

    @staticmethod
    def _summary(reports: dict[str, Any]) -> dict[str, Any]:
        concerns = [
            name.removesuffix("_report")
            for name, report in reports.items()
            if isinstance(report, dict)
            and (
                float(report.get("affected_area_ratio") or report.get("shine_area_ratio") or report.get("roughness_area_ratio") or report.get("redness_area_ratio") or 0) > 0.03
                or report.get("status") == "model_not_available"
            )
        ]
        return {
            "overall_skin_score": None,
            "primary_concerns": concerns[:6],
            "confidence": None,
            "explanation": "Merged structured visual-indicator report. No medical diagnosis is made.",
        }

    @staticmethod
    def _quality_rejection(
        sid: str,
        request_id: str,
        user_id: str | None,
        quality: dict[str, Any],
        face: dict[str, Any],
        t0: float,
    ) -> dict[str, Any]:
        return {
            "success": False,
            "scan_id": sid,
            "request_id": request_id,
            "status": "failed",
            "rejection_type": "image_quality",
            "reason_codes": quality.get("reason_codes", []),
            "image_quality": quality,
            "quality": quality,
            "face_detection": face,
            "face": face,
            "skin_mask_quality": {"status": "not_run"},
            "facial_regions": {},
            "acne_report": {},
            "pigmentation_report": {},
            "pih_report": {},
            "melasma_report": {},
            "uv_damage_visual_report": {},
            "wrinkle_report": {},
            "pore_report": {},
            "oiliness_report": {},
            "dryness_report": {},
            "redness_report": {},
            "skin_tone_report": {},
            "skin_type_report": {},
            "recommended_next_steps": [],
            "disclaimer": DISCLAIMER,
            "masks": {},
            "heatmaps": {},
            "summary": {"primary_concerns": quality.get("reason_codes", []), "confidence": 0.0},
            "assets": {},
            "timings_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 2)},
            "user_id": user_id,
        }


def _section_report_status(section_key: str, report: dict[str, Any]) -> str:
    raw_status = str(report.get("status") or "")
    model_status = report.get("model_status") if isinstance(report.get("model_status"), dict) else {}
    model_state = str(model_status.get("status") or "")
    refinement = report.get("refinement_status") if isinstance(report.get("refinement_status"), dict) else {}
    refinement_state = str(refinement.get("status") or "")

    if raw_status in {"insufficient_skin_area", "insufficient_quality"}:
        return REPORT_STATUS_INSUFFICIENT_QUALITY
    if raw_status == "model_not_available" or model_state == "model_not_available":
        if section_key in {"pih_report", "pigmentation_report"} and _has_heuristic_output(report):
            return REPORT_STATUS_PARTIAL
        return REPORT_STATUS_MODEL_NOT_AVAILABLE
    if "heuristic_fallback" in raw_status or raw_status == "heuristic_fusion_estimate":
        return REPORT_STATUS_PARTIAL
    if refinement_state == "model_not_available":
        return REPORT_STATUS_PARTIAL
    if raw_status in {"failed", "error"}:
        return REPORT_STATUS_INSUFFICIENT_QUALITY
    if raw_status in {"success", "calibrated_color_estimate", "rule_based_estimate"}:
        return REPORT_STATUS_OK
    if "opencv" in raw_status or "heuristic" in raw_status or "hsv_lab" in raw_status:
        return REPORT_STATUS_OK
    return REPORT_STATUS_PARTIAL if raw_status else REPORT_STATUS_OK


def _has_heuristic_output(report: dict[str, Any]) -> bool:
    return any(
        key in report
        for key in (
            "affected_area_ratio",
            "region_scores",
            "mask_url",
            "heatmap_url",
            "detections",
        )
    )


def _section_result_type(section_key: str, report: dict[str, Any], report_status: str) -> str:
    if report_status == REPORT_STATUS_MODEL_NOT_AVAILABLE:
        return "unavailable"
    if "heuristic" in str(report.get("status") or "").lower():
        return "heuristic"
    method = str(report.get("method") or "").lower()
    model_state = ""
    model_status = report.get("model_status")
    if isinstance(model_status, dict):
        model_state = str(model_status.get("status") or "").lower()
    if model_state in {"success", "model_loaded"}:
        return "model"
    if "lightgbm" in method or "yolo" in method and report.get("status") == "success":
        return "model"
    if "rule" in method or section_key == "melasma_report":
        return "rule"
    if "opencv" in method or "hsv" in method or "lab" in method or "texture" in method:
        return "heuristic"
    return "mixed" if report_status == REPORT_STATUS_PARTIAL else "heuristic"


def _section_explanation(section_key: str, report: dict[str, Any], report_status: str) -> str:
    label = str(report.get("label") or _section_title(section_key))
    if report_status == REPORT_STATUS_MODEL_NOT_AVAILABLE:
        return f"{label}: the trained model artifact is not available, so no model-based result was produced for this section."
    if report_status == REPORT_STATUS_INSUFFICIENT_QUALITY:
        return f"{label}: there was not enough usable skin area or image quality for a reliable estimate in this section."

    if section_key == "acne_report":
        count = int(report.get("lesion_like_count") or 0)
        if report_status == REPORT_STATUS_PARTIAL:
            return f"{label}: YOLO acne detection ran and found {count} acne-like visual indicators; mask refinement used a fallback because the refinement model is unavailable."
        return f"{label}: YOLO acne detection ran and found {count} acne-like visual indicators."
    if section_key == "skin_type_report":
        estimate = report.get("skin_type_estimate")
        if estimate:
            model_status = report.get("model_status") if isinstance(report.get("model_status"), dict) else {}
            if model_status.get("status") != "model_loaded":
                return f"{label}: a documented heuristic fallback estimated cosmetic skin type indicators as {estimate} because the LightGBM model could not be loaded."
            return f"{label}: the LightGBM fusion model estimated cosmetic skin type indicators as {estimate}."
    if section_key == "skin_tone_report":
        fitz = report.get("fitzpatrick_estimate")
        undertone = report.get("undertone")
        if fitz and undertone:
            return f"{label}: LAB and YCbCr color features estimated Fitzpatrick range {fitz} with {undertone} undertone."
    if section_key == "pigmentation_report":
        return f"{label}: pigmentation-like contrast was estimated from LAB color differences; the U-Net model is unavailable, so treat this as a visual screening estimate."
    if section_key == "pih_report":
        return f"{label}: PIH-like marks were estimated using LAB/HSV color analysis because the spot detector is unavailable."
    if section_key == "melasma_report":
        return f"{label}: symmetry and LAB patch rules estimated melasma-like visual pattern indicators."
    if section_key == "uv_damage_visual_report":
        return f"{label}: texture and pigmentation-pattern heuristics estimated UV-damage-like visual indicators."
    if section_key == "wrinkle_report":
        return f"{label}: OpenCV line and texture analysis estimated fine-line or wrinkle-like visual indicators."
    if section_key == "pore_report":
        return f"{label}: OpenCV texture analysis estimated pore visibility indicators."
    if section_key == "oiliness_report":
        return f"{label}: HSV/LAB highlight analysis estimated shine and oiliness-like visual indicators."
    if section_key == "dryness_report":
        return f"{label}: OpenCV texture roughness analysis estimated dryness or flakiness-like visual indicators."
    if section_key == "redness_report":
        return f"{label}: HSV/LAB redness analysis estimated redness-like visual indicators."
    return f"{label}: this section contains AI-estimated visual indicators only."


def _section_title(section_key: str) -> str:
    return section_key.removesuffix("_report").replace("_", " ")
