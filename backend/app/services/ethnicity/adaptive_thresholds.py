"""adaptive_thresholds.py — Skin-tone-aware adaptive thresholds for analysis modules."""
from __future__ import annotations
from typing import Any


# Fitzpatrick-type-aware threshold adjustments
# Keys: Fitzpatrick type I-VI
# Values: multipliers for redness, acne, pigmentation detection thresholds
_THRESHOLD_ADJUSTMENTS: dict[str, dict[str, float]] = {
    "I":   {"redness": 0.8, "pigmentation": 1.0, "acne": 1.0},
    "II":  {"redness": 0.85, "pigmentation": 1.0, "acne": 1.0},
    "III": {"redness": 1.0, "pigmentation": 1.0, "acne": 1.0},
    "IV":  {"redness": 1.1, "pigmentation": 0.9, "acne": 1.0},
    "V":   {"redness": 1.2, "pigmentation": 0.85, "acne": 1.05},
    "VI":  {"redness": 1.3, "pigmentation": 0.8, "acne": 1.1},
}


def get_adaptive_thresholds(fitzpatrick_type: str) -> dict[str, Any]:
    """
    Return skin-tone-calibrated threshold multipliers for analysis modules.
    Falls back to neutral (1.0) multipliers for unknown types.
    """
    adjustments = _THRESHOLD_ADJUSTMENTS.get(fitzpatrick_type, {"redness": 1.0, "pigmentation": 1.0, "acne": 1.0})
    return {
        "fitzpatrick_type": fitzpatrick_type,
        "threshold_multipliers": adjustments,
        "note": "Multipliers adjust detection sensitivity for skin tone. Not a clinical calibration.",
    }
