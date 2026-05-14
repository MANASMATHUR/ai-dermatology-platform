"""active_overuse_detector.py — Detect overuse of active ingredients in a routine."""
from __future__ import annotations
from typing import Any

# Active ingredients with recommended max frequency per week
_ACTIVE_LIMITS: dict[str, dict[str, Any]] = {
    "retinol":          {"max_per_week": 3, "note": "Start 2-3x/week; increase gradually."},
    "tretinoin":        {"max_per_week": 3, "note": "Prescription strength; use as directed."},
    "aha":              {"max_per_week": 4, "note": "Over-exfoliation can damage skin barrier."},
    "glycolic acid":    {"max_per_week": 4, "note": "Over-exfoliation can damage skin barrier."},
    "lactic acid":      {"max_per_week": 4, "note": "Over-exfoliation can damage skin barrier."},
    "bha":              {"max_per_week": 4, "note": "Over-exfoliation can damage skin barrier."},
    "salicylic acid":   {"max_per_week": 4, "note": "Over-exfoliation can damage skin barrier."},
    "benzoyl peroxide": {"max_per_week": 7, "note": "Daily use is common but can cause dryness."},
    "vitamin c":        {"max_per_week": 7, "note": "Generally safe daily; watch for irritation."},
    "niacinamide":      {"max_per_week": 7, "note": "Generally well-tolerated daily."},
    "kojic acid":       {"max_per_week": 5, "note": "Limit use to avoid irritation."},
    "hydroquinone":     {"max_per_week": 7, "note": "Prescription-strength; use as directed."},
}


def detect_overuse(
    active_usage: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Detect overuse of active ingredients.

    Args:
        active_usage: List of dicts with keys:
            - "ingredient": str (ingredient name)
            - "frequency_per_week": int (times used per week)

    Returns:
        JSON-safe dict with overuse flags and guidance.
    """
    overuse_flags: list[dict[str, Any]] = []

    for entry in active_usage:
        ingredient = entry.get("ingredient", "").lower().strip()
        freq = int(entry.get("frequency_per_week", 0))

        for key, limits in _ACTIVE_LIMITS.items():
            if key in ingredient:
                if freq > limits["max_per_week"]:
                    overuse_flags.append({
                        "ingredient": ingredient,
                        "used_per_week": freq,
                        "recommended_max": limits["max_per_week"],
                        "note": limits["note"],
                    })
                break

    return {
        "overuse_detected": len(overuse_flags) > 0,
        "flags": overuse_flags,
        "disclaimer": (
            "AI-estimated overuse check based on general guidelines. "
            "Consult a dermatologist for personalized advice."
        ),
    }
