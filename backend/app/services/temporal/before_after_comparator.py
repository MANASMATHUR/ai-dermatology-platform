"""before_after_comparator.py — Compare two scan reports for before/after analysis."""
from __future__ import annotations
from typing import Any

_SCORE_KEYS = [
    ("indicators.glow.glow_score", "glow"),
    ("indicators.redness.redness_score", "redness"),
    ("indicators.texture.texture_score", "texture"),
    ("indicators.pigmentation.pigmentation_score", "pigmentation"),
    ("indicators.aging.aging_score", "aging"),
]


def _get(d: dict, dotpath: str) -> float | None:
    parts = dotpath.split(".")
    val = d
    for p in parts:
        if isinstance(val, dict):
            val = val.get(p)
        else:
            return None
    return float(val) if isinstance(val, (int, float)) else None


def compare_scans(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare two scan reports and return per-indicator deltas.

    Args:
        before: Earlier scan report dict.
        after: Later scan report dict.

    Returns:
        JSON-safe comparison dict with deltas and overall direction.
    """
    comparisons: list[dict[str, Any]] = []
    improving_count = 0
    worsening_count = 0

    for dotpath, label in _SCORE_KEYS:
        b_val = _get(before, dotpath)
        a_val = _get(after, dotpath)
        if b_val is None or a_val is None:
            comparisons.append({"indicator": label, "before": b_val, "after": a_val, "delta": None, "direction": "unknown"})
            continue
        delta = round(a_val - b_val, 4)
        # For redness/pigmentation/aging: lower is better; for glow/texture: higher is better
        positive_direction = label in ("glow", "texture")
        improved = (delta > 0.02 and positive_direction) or (delta < -0.02 and not positive_direction)
        worsened = (delta < -0.02 and positive_direction) or (delta > 0.02 and not positive_direction)
        direction = "improving" if improved else ("worsening" if worsened else "stable")
        if improved:
            improving_count += 1
        elif worsened:
            worsening_count += 1
        comparisons.append({"indicator": label, "before": b_val, "after": a_val, "delta": delta, "direction": direction})

    overall = "improving" if improving_count > worsening_count else ("worsening" if worsening_count > improving_count else "stable")

    return {
        "before_date": before.get("date") or before.get("generated_at"),
        "after_date": after.get("date") or after.get("generated_at"),
        "comparisons": comparisons,
        "overall_direction": overall,
        "disclaimer": "AI-estimated comparison based on visual indicators — not a clinical assessment.",
    }
