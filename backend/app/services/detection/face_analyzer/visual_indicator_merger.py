"""visual_indicator_merger.py — Merge all module outputs into one JSON-safe report dict."""
from __future__ import annotations
from typing import Any
import numpy as np


def _safe(v: Any) -> Any:
    """Recursively make a value JSON-safe."""
    if isinstance(v, dict):
        return {k: _safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(i) for i in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, float) and v != v:  # NaN
        return None
    return v


def _score(d: dict[str, Any], key: str) -> float | None:
    v = d.get(key)
    return float(v) if isinstance(v, (int, float)) and v == v else None


def merge_indicators(
    face: dict[str, Any],
    quality: dict[str, Any],
    skin_tone: dict[str, Any],
    regions: dict[str, Any],
    acne: dict[str, Any],
    pigmentation: dict[str, Any],
    aging: dict[str, Any],
    redness: dict[str, Any],
    texture: dict[str, Any],
    glow: dict[str, Any],
    symmetry: dict[str, Any],
    lips: dict[str, Any],
    beard: dict[str, Any],
    hairline: dict[str, Any],
    heatmaps: dict[str, Any],
) -> dict[str, Any]:
    """
    Merge all module outputs into the canonical output contract.

    Returns JSON-safe dict matching the Phase 6 output contract.
    """
    # Derive top-level confidence from quality score
    qs = quality.get("quality_score") or 0.0
    confidence = round(float(qs) / 100.0 if qs > 1 else float(qs), 4)

    # Aggregate severity score for escalation check
    acne_score = _score(acne, "severity_score") or _score(acne, "acne_score")
    redness_score = _score(redness, "redness_score")
    barrier_score = _score(redness, "barrier_damage_score")
    pig_score = _score(pigmentation, "pigmentation_score")
    aging_score = _score(aging, "aging_score") or _score(aging, "overall_aging_score")

    escalation_indicators = {
        "acne": {"severity_score": acne_score},
        "redness": {
            "redness_score": redness_score,
            "barrier_damage_score": barrier_score,
        },
        "pigmentation": {"pigmentation_score": pig_score},
        "aging": {"aging_score": aging_score},
        "issues": quality.get("issues", []),
    }

    return _safe({
        "analysis_type": "AI-estimated visual indicators",
        "medical_disclaimer": "Not a medical diagnosis.",
        "confidence": confidence,
        "quality": quality,
        "face": face,
        "skin_tone": skin_tone,
        "regions": regions,
        "indicators": {
            "acne": acne,
            "pigmentation": pigmentation,
            "aging": aging,
            "redness": redness,
            "texture": texture,
            "glow": glow,
            "symmetry": symmetry,
            "lips": lips,
            "beard": beard,
            "hairline": hairline,
        },
        "heatmaps": heatmaps,
        "_escalation_indicators": escalation_indicators,
    })
