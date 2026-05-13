"""
face_analysis_pipeline.py — High-level face skin analysis pipeline.

Orchestrates all detection modules into one JSON-safe report.
All outputs are AI-estimated visual indicators — not medical diagnoses.
"""
from __future__ import annotations
import logging
import time
from typing import Any

import cv2
import numpy as np

from .visual_indicator_merger import merge_indicators
from .ai_review_ready_report import build_report

logger = logging.getLogger(__name__)

DISCLAIMER = "AI-estimated visual indicators — not a medical diagnosis."


# ── Safe module callers ───────────────────────────────────────────────────────

def _call(fn, *args, **kwargs) -> dict[str, Any]:
    """Call a detection function, returning error dict on any exception."""
    try:
        return fn(*args, **kwargs) or {}
    except Exception as exc:
        logger.warning("Module %s failed: %s", getattr(fn, "__name__", fn), exc)
        return {"error": str(exc)}


def _glow_score(texture: dict, redness: dict, dryness: dict) -> dict[str, Any]:
    """Compute a composite glow score from texture, redness, and dryness."""
    t = texture.get("texture_score")
    r = redness.get("redness_score")
    d = dryness.get("dryness_score")
    scores = [v for v in [t, r, d] if isinstance(v, (int, float)) and v == v]
    if not scores:
        return {"glow_score": None, "note": "insufficient_data"}
    # Glow = high texture, low redness, low dryness
    t_val = float(t) if isinstance(t, (int, float)) else 0.5
    r_val = float(r) if isinstance(r, (int, float)) else 0.0
    d_val = float(d) if isinstance(d, (int, float)) else 0.0
    glow = round(t_val * 0.5 + (1.0 - r_val) * 0.3 + (1.0 - d_val) * 0.2, 4)
    return {"glow_score": glow, "disclaimer": DISCLAIMER}


def _lip_analysis(face_crop: np.ndarray, regions: dict) -> dict[str, Any]:
    """Lightweight lip dryness proxy using saturation in mouth region."""
    try:
        mouth_bbox = (regions.get("regions", {}).get("mouth") or {}).get("bbox")
        if mouth_bbox and face_crop is not None and face_crop.size > 0:
            x1, y1, x2, y2 = mouth_bbox
            lip_crop = face_crop[max(0, y1):y2, max(0, x1):x2]
            if lip_crop.size > 0:
                hsv = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2HSV).astype(np.float32)
                mean_sat = float(np.mean(hsv[:, :, 1]))
                dryness = round(1.0 - mean_sat / 255.0, 4)
                return {"lip_dryness_proxy": dryness, "disclaimer": DISCLAIMER}
    except Exception:
        pass
    return {"lip_dryness_proxy": None, "note": "not_analyzed"}


def _beard_analysis(face_crop: np.ndarray, redness_score: float | None) -> dict[str, Any]:
    """Beard-area irritation proxy: redness in lower face region."""
    if redness_score is not None:
        irritation = round(float(redness_score) * 0.8, 4)
        return {"beard_irritation_proxy": irritation, "disclaimer": DISCLAIMER}
    return {"beard_irritation_proxy": None, "note": "not_analyzed"}


def _hairline_analysis(face_crop: np.ndarray, regions: dict) -> dict[str, Any]:
    """Hairline visibility proxy from forehead region edge density."""
    try:
        forehead_bbox = (regions.get("regions", {}).get("forehead") or {}).get("bbox")
        if forehead_bbox and face_crop is not None and face_crop.size > 0:
            x1, y1, x2, y2 = forehead_bbox
            fh_crop = face_crop[max(0, y1):y2, max(0, x1):x2]
            if fh_crop.size > 0:
                gray = cv2.cvtColor(fh_crop, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 30, 100)
                density = round(float(np.sum(edges > 0) / max(edges.size, 1)), 4)
                return {"hairline_edge_density": density, "disclaimer": DISCLAIMER}
    except Exception:
        pass
    return {"hairline_edge_density": None, "note": "not_analyzed"}


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_face_analysis_pipeline(
    image_bgr: np.ndarray,
    request_id: str | None = None,
    user_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the full face skin analysis pipeline on a BGR image.

    Steps:
    1. Validate input
    2. Face detection + quality gate
    3. Landmark extraction
    4. Facial region mapping
    5. Skin tone calibration
    6. Redness analysis
    7. Texture / dryness / pore analysis
    8. Pigmentation analysis
    9. Aging / fine-line analysis
    10. Glow score
    11. Face symmetry
    12. Lips / beard / hairline
    13. Heatmap metadata
    14. Merge + build report

    Returns:
        JSON-safe report dict matching the Phase 6 output contract.
    """
    t0 = time.monotonic()

    # ── 1. Validate ───────────────────────────────────────────────────────────
    if image_bgr is None or image_bgr.size == 0:
        return {
            "analysis_type": "AI-estimated visual indicators",
            "medical_disclaimer": "Not a medical diagnosis.",
            "status": "rejected",
            "reason": "empty_image",
        }

    # ── 2. Face detection + quality gate ─────────────────────────────────────
    from backend.app.services.face_acquisition.face_detector import detect_face_bbox
    from backend.app.services.face_acquisition.frame_quality import assess_frame_quality

    face_result = _call(detect_face_bbox, image_bgr)
    bbox = face_result.get("bbox")
    quality = _call(assess_frame_quality, image_bgr)

    # ── 3. Landmark extraction ────────────────────────────────────────────────
    from backend.app.services.face_acquisition.landmark_extractor import extract_landmarks
    lm_result = _call(extract_landmarks, image_bgr)
    landmarks = lm_result.get("landmarks")

    # ── 4. Facial region mapping ──────────────────────────────────────────────
    from backend.app.services.segmentation.facial_region_mapper import map_facial_regions
    regions = _call(map_facial_regions, image_bgr, landmarks)

    # ── 5. Skin tone calibration ──────────────────────────────────────────────
    from backend.app.services.ethnicity.skin_tone_classifier import classify_skin_tone
    from backend.app.services.preprocessing.skin_tone_calibration import calibrate_skin_tone

    face_crop = image_bgr
    if bbox:
        x1, y1, x2, y2 = bbox
        crop = image_bgr[max(0, y1):y2, max(0, x1):x2]
        if crop.size > 0:
            face_crop = crop

    skin_tone = _call(classify_skin_tone, face_crop)
    calibration = _call(calibrate_skin_tone, face_crop)
    skin_tone["calibration"] = calibration

    # ── 6. Redness / barrier ──────────────────────────────────────────────────
    from backend.app.services.detection.redness.redness_map import analyze_redness
    from backend.app.services.detection.redness.barrier_damage import estimate_barrier_damage

    redness = _call(analyze_redness, face_crop)
    barrier = _call(
        estimate_barrier_damage,
        face_crop,
        redness_score=redness.get("redness_score"),
    )
    redness["barrier_damage_score"] = barrier.get("barrier_damage_score")

    # ── 7. Texture / dryness / pores ─────────────────────────────────────────
    from backend.app.services.detection.texture.skin_texture_score import compute_texture_score
    from backend.app.services.detection.texture.dryness_detection import detect_dryness
    from backend.app.services.detection.texture.pore_analysis import analyze_pores

    texture = _call(compute_texture_score, face_crop)
    dryness = _call(detect_dryness, face_crop)
    pores = _call(analyze_pores, face_crop)
    texture.update({
        "dryness_score": dryness.get("dryness_score"),
        "oiliness_score": dryness.get("oiliness_score"),
        "pore_visibility_score": pores.get("pore_visibility_score"),
    })

    # ── 8. Pigmentation ───────────────────────────────────────────────────────
    from backend.app.services.detection.pigmentation.pigmentation_detector import detect_pigmentation
    pigmentation = _call(detect_pigmentation, face_crop)

    # ── 9. Aging ──────────────────────────────────────────────────────────────
    # Use classical proxy (Laplacian variance as fine-line proxy) since
    # the aging pipeline requires model files. Mark as classical fallback.
    aging = _aging_proxy(face_crop)

    # ── 10. Glow score ────────────────────────────────────────────────────────
    glow = _glow_score(texture, redness, dryness)

    # ── 11. Face symmetry ─────────────────────────────────────────────────────
    from .face_symmetry_analyzer import analyze_symmetry
    h, w = image_bgr.shape[:2]
    symmetry = _call(analyze_symmetry, landmarks, w, h)

    # ── 12. Lips / beard / hairline ───────────────────────────────────────────
    lips = _lip_analysis(face_crop, regions)
    beard = _beard_analysis(face_crop, redness.get("redness_score"))
    hairline = _hairline_analysis(face_crop, regions)

    # ── 13. Heatmap metadata ──────────────────────────────────────────────────
    from backend.app.services.realtime.realtime_heatmap_stream import generate_heatmap_stream_payload
    heatmaps = _call(generate_heatmap_stream_payload, face_crop)

    # ── 14. Merge + build report ──────────────────────────────────────────────
    processing_ms = round((time.monotonic() - t0) * 1000, 1)

    merged = merge_indicators(
        face=face_result,
        quality={**quality, "quality_score": round(quality.get("quality_score", 0.0) * 100, 1)},
        skin_tone=skin_tone,
        regions=regions,
        acne={},  # acne pipeline requires model files — not run here
        pigmentation=pigmentation,
        aging=aging,
        redness=redness,
        texture=texture,
        glow=glow,
        symmetry=symmetry,
        lips=lips,
        beard=beard,
        hairline=hairline,
        heatmaps=heatmaps,
    )

    report = build_report(
        merged,
        request_id=request_id,
        processing_ms=processing_ms,
        recommendations=_basic_recommendations(texture, redness, dryness, pigmentation),
    )
    report["status"] = "complete"
    return report


def _aging_proxy(face_crop: np.ndarray) -> dict[str, Any]:
    """Classical aging proxy: Laplacian variance as fine-line indicator."""
    try:
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        # High variance = more texture/lines
        aging_score = round(float(np.clip(lap_var / 600.0, 0.0, 1.0)), 4)
        return {
            "aging_score": aging_score,
            "method": "classical_laplacian_proxy",
            "note": "Deep model not loaded — classical fallback used. Confidence reduced.",
            "disclaimer": DISCLAIMER,
        }
    except Exception as exc:
        return {"aging_score": None, "error": str(exc)}


def _basic_recommendations(
    texture: dict, redness: dict, dryness: dict, pigmentation: dict
) -> list[str]:
    """Generate basic routine recommendations from indicator scores."""
    recs: list[str] = []
    if (dryness.get("dryness_score") or 0) > 0.5:
        recs.append("Consider a hydrating moisturizer with hyaluronic acid.")
    if (redness.get("redness_score") or 0) > 0.5:
        recs.append("Use a gentle, fragrance-free cleanser to reduce irritation.")
    if (texture.get("pore_visibility_score") or 0) > 0.5:
        recs.append("Niacinamide may help reduce visible pore appearance.")
    if (pigmentation.get("pigmentation_score") or 0) > 0.5:
        recs.append("Daily SPF 30+ sunscreen helps prevent further pigmentation.")
    if not recs:
        recs.append("Maintain a consistent cleanse-moisturize-SPF routine.")
    recs.append("Consult a dermatologist for persistent, severe, or worsening symptoms.")
    return recs
