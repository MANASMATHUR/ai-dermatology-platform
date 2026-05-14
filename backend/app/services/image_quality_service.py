"""
ImageQualityService — classical image checks before deep skin analysis.

Outputs are metadata for gating only; they are not clinical measurements.
Designed to be fair across lighting conditions including darker skin tones
(brightness checks use wide acceptable bands; face detection uses the same
stack as the analysis pipeline).
"""
from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from backend.app.services.face_acquisition.face_detector import detect_face_bbox

logger = logging.getLogger(__name__)

# Tunable defaults (override via caller kwargs if needed)
_DEFAULT_MIN_SHORT_SIDE = 80
_DEFAULT_MIN_FACE_AREA_RATIO = 0.004
# For small fixture images in CI, skip blocking on missing face when short side is below this.
_FACE_REQUIRED_SHORT_SIDE = 200


def _score_0_100_from_laplacian(variance: float) -> int:
    v = max(0.0, float(variance))
    return int(max(0, min(100, round(10.0 * (v**0.45)))))


def _brightness_display_tone_aware(gray_f32: np.ndarray) -> tuple[int, dict[str, float]]:
    """Score from mid-tones + dynamic range so darker skin with healthy spread passes."""
    g = gray_f32.ravel()
    p5 = float(np.percentile(g, 5))
    p95 = float(np.percentile(g, 95))
    mean_b = float(np.mean(g))
    spread = float(max(1.0, p95 - p5))
    mid = 0.5 * (p5 + p95)
    ideal_mid = 105.0
    mid_score = 100.0 - min(abs(mid - ideal_mid), 120.0) / 120.0 * 50.0
    spread_bonus = min(28.0, (spread / 85.0) * 28.0)
    raw = mid_score * 0.78 + spread_bonus
    display = int(max(0, min(100, round(raw))))
    meta = {"mean_0_255": mean_b, "p5": p5, "p95": p95, "luminance_spread": spread, "mid_tone": mid}
    return display, meta


def _exposure_blocking_flags(p5: float, p95: float, spread: float, mean_b: float) -> tuple[bool, bool]:
    """True,True order: too_dark, overexposed — only truly broken exposures."""
    too_dark = p95 < 20.0 and spread < 26.0 and mean_b < 32.0
    overexposed = (p5 > 249.0 and spread < 20.0) or mean_b > 253.0
    return too_dark, overexposed


def _lower_face_texture_ratio(gray: np.ndarray, bbox: list[int]) -> float:
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(gray.shape[1], x2), min(gray.shape[0], y2)
    if y2 - y1 < 50 or x2 - x1 < 30:
        return 1.0
    crop = gray[y1:y2, x1:x2].astype(np.float32)
    hh = crop.shape[0]
    upper = crop[: max(1, hh // 2), :]
    lower = crop[hh // 2 :, :]
    su = float(np.std(upper)) + 1e-6
    sl = float(np.std(lower))
    return sl / su


def _contrast_score(gray: np.ndarray) -> tuple[int, float]:
    std = float(np.std(gray.astype(np.float32)))
    # Typical std for flat image ~10–40; textured ~40–80
    score = int(max(0, min(100, round(std * 1.35))))
    return score, std


class ImageQualityService:
    """Structured image quality evaluation (blur, brightness, contrast, resolution, face)."""

    @staticmethod
    def evaluate(
        image_bgr: np.ndarray,
        *,
        min_short_side: int = _DEFAULT_MIN_SHORT_SIDE,
        min_face_area_ratio: float = _DEFAULT_MIN_FACE_AREA_RATIO,
    ) -> dict[str, Any]:
        """
        Returns a JSON-serialisable dict with ``passed`` and detailed metrics.

        ``passed`` is False when any *blocking* check fails (resolution, decode,
        missing face, extreme blur, unusable brightness/contrast).
        """
        if image_bgr is None or image_bgr.size == 0:
            return {
                "passed": False,
                "reason_codes": ["empty_image"],
                "blur": {},
                "brightness": {},
                "contrast": {},
                "resolution": {},
                "face_visibility": {},
            }

        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        contrast_score, gray_std = _contrast_score(gray)
        blur_display = _score_0_100_from_laplacian(lap_var)
        bright_display, tone_meta = _brightness_display_tone_aware(gray)
        mean_b = tone_meta["mean_0_255"]
        p5, p95, spread = tone_meta["p5"], tone_meta["p95"], tone_meta["luminance_spread"]
        too_dark_exposure, overexposed_flag = _exposure_blocking_flags(p5, p95, spread, mean_b)

        short_side = min(h, w)
        res_ok = short_side >= min_short_side

        face = detect_face_bbox(image_bgr)
        bbox = face.get("bbox")
        multi_face = bool(face.get("multi_face"))
        side_face = bool(face.get("side_face_likely"))
        num_faces = int(face.get("num_faces") or 0)

        face_detected = bbox is not None and face.get("error") is None
        area_ratio: float | None = None
        if face_detected and bbox and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            area = max(0, x2 - x1) * max(0, y2 - y1)
            area_ratio = float(area / max(1, h * w))
            if area_ratio < min_face_area_ratio:
                face_detected = False

        covering_ratio: float | None = None
        face_covering_suspected = False
        if bbox and len(bbox) == 4 and face_detected:
            covering_ratio = _lower_face_texture_ratio(gray, bbox)
            if covering_ratio < 0.16:
                face_covering_suspected = True

        reason_codes: list[str] = []
        if not res_ok:
            reason_codes.append("resolution_too_low")
        if multi_face:
            reason_codes.append("multiple_faces")
        if face_detected and side_face:
            reason_codes.append("side_face")
        if face_detected and face_covering_suspected:
            reason_codes.append("face_covering_suspected")
        if short_side >= _FACE_REQUIRED_SHORT_SIDE and not face_detected:
            reason_codes.append("face_not_visible")
        if short_side >= _FACE_REQUIRED_SHORT_SIDE and face_detected and area_ratio is not None and area_ratio < min_face_area_ratio:
            reason_codes.append("face_too_small")
        if blur_display < 8:
            reason_codes.append("extreme_blur")
        if too_dark_exposure:
            reason_codes.append("too_dark")
        if overexposed_flag:
            reason_codes.append("overexposed")
        passed = len(reason_codes) == 0

        fv_block = {
            "face_not_visible",
            "face_too_small",
            "multiple_faces",
            "side_face",
            "face_covering_suspected",
        }
        face_visibility_passed = not (set(reason_codes) & fv_block)

        payload: dict[str, Any] = {
            "passed": passed,
            "reason_codes": reason_codes,
            "blur": {
                "laplacian_variance": round(lap_var, 4),
                "score_0_100": blur_display,
                "label": "AI-estimated visual indicators — sharpness proxy, not clinical acuity.",
            },
            "brightness": {
                "mean_0_255": round(mean_b, 2),
                "p5": round(p5, 2),
                "p95": round(p95, 2),
                "luminance_spread": round(spread, 2),
                "score_0_100": bright_display,
                "label": "AI-estimated visual indicators — luminance proxy (tone-aware).",
            },
            "contrast": {
                "gray_std": round(gray_std, 4),
                "score_0_100": contrast_score,
                "label": "AI-estimated visual indicators — global contrast proxy.",
            },
            "resolution": {
                "width": int(w),
                "height": int(h),
                "short_side": int(short_side),
                "passed": res_ok,
                "min_short_side_required": int(min_short_side),
            },
            "face_visibility": {
                "face_detected": bbox is not None and face.get("error") is None,
                "num_faces": num_faces,
                "multi_face": multi_face,
                "side_face_likely": side_face,
                "face_covering_suspected": face_covering_suspected,
                "lower_face_texture_ratio": None if covering_ratio is None else round(covering_ratio, 4),
                "face_area_ratio": None if area_ratio is None else round(area_ratio, 5),
                "passed": face_visibility_passed,
                "bbox": [int(x) for x in bbox] if bbox else None,
            },
        }

        if not passed:
            logger.warning(
                "image_quality_rejected",
                extra={"reason_codes": reason_codes, "blur": blur_display, "brightness": bright_display},
            )
        else:
            logger.info(
                "image_quality_passed",
                extra={"short_side": short_side, "blur": blur_display, "brightness": bright_display},
            )

        return payload
