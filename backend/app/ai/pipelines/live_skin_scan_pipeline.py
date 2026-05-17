"""Guided multi-angle skin scan orchestration.

This module analyzes selected camera frames. It is not a true medical or depth
based 3D scan; it returns AI-estimated visual indicators from multiple 2D views.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from backend.app.ai.models.face.mediapipe_face_detector import MediaPipeFaceDetector
from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline
from backend.app.ai.quality.image_quality import evaluate_image_quality
from backend.app.ai.utils.json_utils import json_safe

LIVE_SCAN_DISCLAIMER = "AI-estimated visual indicators only. Not a medical diagnosis."
REQUIRED_STEPS = {"front", "left", "right"}
POSE_ESTIMATES = {
    "front": {"yaw": 0, "pitch": 0, "roll": 0, "pose_label": "front", "method": "guided_step_label"},
    "left": {"yaw": -20, "pitch": 0, "roll": 0, "pose_label": "slight_left", "method": "guided_step_label"},
    "right": {"yaw": 20, "pitch": 0, "roll": 0, "pose_label": "slight_right", "method": "guided_step_label"},
    "up": {"yaw": 0, "pitch": 12, "roll": 0, "pose_label": "slight_up", "method": "guided_step_label"},
    "down": {"yaw": 0, "pitch": -12, "roll": 0, "pose_label": "slight_down", "method": "guided_step_label"},
    "close_up": {"yaw": 0, "pitch": 0, "roll": 0, "pose_label": "close_up", "method": "guided_step_label"},
}


def _public_reason_codes(codes: list[str] | tuple[str, ...] | None) -> list[str]:
    aliases = {
        "face_not_visible": "no_face",
        "extreme_blur": "blurry",
        "too_dark": "low_light",
    }
    out: list[str] = []
    for code in codes or []:
        public = aliases.get(str(code), str(code))
        if public and public not in out:
            out.append(public)
    return out


def _score_from_quality(quality: dict[str, Any]) -> float:
    scores = quality.get("scores") if isinstance(quality.get("scores"), dict) else {}
    blur = float(scores.get("blur_0_100") or 0.0)
    lighting = scores.get("lighting") if isinstance(scores.get("lighting"), dict) else {}
    exposure = float(lighting.get("brightness_score") or lighting.get("exposure_score") or 70.0)
    face_penalty = 30.0 if "no_face" in _public_reason_codes(quality.get("reason_codes")) else 0.0
    return max(0.0, min(100.0, (blur * 0.5) + (exposure * 0.5) - face_penalty))


def _coverage(usable_steps: set[str], all_steps: list[str]) -> dict[str, Any]:
    ordered = ["front", "left", "right", "up", "down", "close_up"]
    required_score = sum(1 for step in REQUIRED_STEPS if step in usable_steps) / len(REQUIRED_STEPS)
    optional_seen = sum(1 for step in {"up", "down", "close_up"} if step in usable_steps)
    optional_score = min(1.0, optional_seen / 2.0)
    score = round((required_score * 75.0) + (optional_score * 25.0))
    return {
        **{step: step in usable_steps for step in ordered if step in set(all_steps) | set(ordered[:5])},
        "coverage_score": int(score),
        "required_steps_present": sorted(REQUIRED_STEPS & usable_steps),
        "missing_required_steps": sorted(REQUIRED_STEPS - usable_steps),
    }


def _metric_aliases(report: dict[str, Any]) -> dict[str, Any]:
    analysis = report.get("analysis") if isinstance(report.get("analysis"), dict) else {}
    return {
        "acne": analysis.get("acne") or report.get("acne") or report.get("acne_report") or {},
        "pigmentation": analysis.get("pigmentation") or report.get("pigmentation") or report.get("pigmentation_report") or {},
        "oiliness": analysis.get("oiliness") or report.get("oiliness_report") or {},
        "dryness": analysis.get("dryness") or report.get("dryness_report") or {},
        "redness": analysis.get("redness") or report.get("redness_report") or {},
        "pores": analysis.get("pores") or report.get("pore_report") or {},
        "aging": analysis.get("aging") or report.get("aging") or report.get("wrinkle_report") or {},
        "skin_tone": analysis.get("skin_tone") or report.get("skin_tone") or report.get("skin_tone_report") or {},
    }


def _merged_analysis(report: dict[str, Any]) -> dict[str, Any]:
    existing = report.get("analysis") if isinstance(report.get("analysis"), dict) else {}
    merged = dict(existing)
    aliases = _metric_aliases(report)
    for key, value in aliases.items():
        if value:
            merged[key] = value
    return merged


def _rejected(
    *,
    request_id: str,
    scan_id: str,
    message: str,
    reason_codes: list[str],
    frame_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return json_safe(
        {
            "success": False,
            "status": "quality_rejected",
            "scan_type": "live_multi_angle",
            "scan_id": scan_id,
            "request_id": request_id,
            "rejection_type": "image_quality",
            "message": message,
            "reason_codes": reason_codes,
            "frame_results": frame_results,
            "disclaimer": LIVE_SCAN_DISCLAIMER,
        }
    )


def analyze_live_skin_scan(
    frames: list[np.ndarray],
    steps: list[str],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze selected live-camera frames and return one merged report."""
    started = time.perf_counter()
    meta = dict(metadata or {})
    request_id = str(meta.get("request_id") or uuid.uuid4())
    scan_id = str(meta.get("scan_id") or request_id).replace("/", "_")[:64]

    if len(frames) < 3:
        return _rejected(
            request_id=request_id,
            scan_id=scan_id,
            message="At least front, left, and right frames are required.",
            reason_codes=["insufficient_frames"],
            frame_results=[],
        )

    face_detector = MediaPipeFaceDetector()
    frame_results: list[dict[str, Any]] = []
    usable: list[dict[str, Any]] = []

    for index, image in enumerate(frames):
        step = steps[index] if index < len(steps) else f"frame_{index + 1}"
        face = face_detector.detect(image)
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
        reason_codes = _public_reason_codes(quality.get("reason_codes"))
        usable_frame = bool(quality.get("passed")) and bool(face.get("bbox")) and not bool(face.get("multi_face"))
        if face.get("multi_face") and "multiple_faces" not in reason_codes:
            reason_codes.append("multiple_faces")
            usable_frame = False
        if not face.get("bbox") and "no_face" not in reason_codes:
            reason_codes.append("no_face")
            usable_frame = False
        frame_result = {
            "index": index,
            "step": step,
            "usable": usable_frame,
            "quality_score": round(_score_from_quality(quality), 2),
            "reason_codes": reason_codes,
            "image_quality": quality,
            "face": face,
            "pose": POSE_ESTIMATES.get(step, {"pose_label": step, "method": "guided_step_label"}),
        }
        frame_results.append(frame_result)
        if usable_frame:
            usable.append({"index": index, "step": step, "image": image, "frame_result": frame_result})

    usable_steps = {str(item["step"]) for item in usable}
    if "front" not in usable_steps:
        return _rejected(
            request_id=request_id,
            scan_id=scan_id,
            message="No usable front-facing frame was captured.",
            reason_codes=["no_usable_front_frame"],
            frame_results=frame_results,
        )
    if len(usable) < 2:
        return _rejected(
            request_id=request_id,
            scan_id=scan_id,
            message="At least two usable face frames are required.",
            reason_codes=["image_quality"],
            frame_results=frame_results,
        )
    if not REQUIRED_STEPS.issubset(usable_steps):
        return _rejected(
            request_id=request_id,
            scan_id=scan_id,
            message="The live scan needs usable front, slight-left, and slight-right frames.",
            reason_codes=["insufficient_angles"],
            frame_results=frame_results,
        )

    best_front = max(
        (item for item in usable if item["step"] == "front"),
        key=lambda item: float(item["frame_result"].get("quality_score") or 0.0),
    )
    core_report = SkinScanPipeline().analyze(
        best_front["image"],
        user_id=meta.get("user_id"),
        scan_id=scan_id,
        metadata={**meta, "request_id": request_id, "scan_type": "live_multi_angle"},
    )
    if not core_report.get("success"):
        return _rejected(
            request_id=request_id,
            scan_id=scan_id,
            message=str(core_report.get("message") or "The best frontal frame did not pass analysis."),
            reason_codes=_public_reason_codes(core_report.get("reason_codes") or ["image_quality"]),
            frame_results=frame_results,
        )

    coverage = _coverage(usable_steps, steps)
    image_quality = {
        "level": "pass",
        "passed": True,
        "reason_codes": [],
        "per_frame": [
            {
                "index": frame["index"],
                "step": frame["step"],
                "usable": frame["usable"],
                "quality_score": frame["quality_score"],
                "reason_codes": frame["reason_codes"],
            }
            for frame in frame_results
        ],
    }
    face = {
        "multi_face": any(bool((frame.get("face") or {}).get("multi_face")) for frame in frame_results),
        "primary_bbox": (best_front["frame_result"].get("face") or {}).get("bbox"),
        "pose_summary": {
            "method": "guided_step_label",
            "captured_steps": sorted(usable_steps),
            "coverage_score": coverage["coverage_score"],
        },
        "per_frame": [
            {
                "index": frame["index"],
                "step": frame["step"],
                "usable": frame["usable"],
                "bbox": (frame.get("face") or {}).get("bbox"),
                "confidence": (frame.get("face") or {}).get("confidence"),
                "pose": frame.get("pose"),
                "reason_codes": frame.get("reason_codes"),
            }
            for frame in frame_results
        ],
    }

    analysis = _merged_analysis(core_report)
    response = {
        **core_report,
        "success": True,
        "status": "success",
        "scan_type": "live_multi_angle",
        "scan_id": scan_id,
        "request_id": request_id,
        "frames_used": len(usable),
        "frames_rejected": len(frames) - len(usable),
        "coverage": coverage,
        "image_quality": image_quality,
        "quality": image_quality,
        "face": face,
        "face_detection": face,
        "analysis": analysis,
        "acne": analysis.get("acne", {}),
        "pigmentation": analysis.get("pigmentation", {}),
        "oiliness": analysis.get("oiliness", {}),
        "dryness": analysis.get("dryness", {}),
        "redness": analysis.get("redness", {}),
        "pores": analysis.get("pores", {}),
        "aging": analysis.get("aging", {}),
        "skin_tone": analysis.get("skin_tone", {}),
        "frame_results": frame_results,
        "disclaimer": LIVE_SCAN_DISCLAIMER,
        "timings_ms": {
            **(core_report.get("timings_ms") if isinstance(core_report.get("timings_ms"), dict) else {}),
            "live_scan_total_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    }
    return json_safe(response)
