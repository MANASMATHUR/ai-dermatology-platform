"""routine_timeline_analyzer.py — Analyze routine history for gaps and missing steps."""
from __future__ import annotations
from typing import Any

# Recommended routine steps for a basic skincare routine
_BASIC_STEPS = {"cleanser", "moisturizer", "sunscreen"}
_FULL_STEPS = _BASIC_STEPS | {"toner", "serum", "eye_cream", "exfoliant"}


def analyze_routine(
    current_routine: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Analyze a current routine for missing essential steps.

    Each routine item should have:
        - "step": str (e.g. "cleanser", "moisturizer")
        - "product": str (optional)
        - "frequency": str (optional, e.g. "daily", "AM", "PM")

    Returns:
        JSON-safe analysis dict.
    """
    present_steps = {item.get("step", "").lower().strip() for item in current_routine}
    missing_basic = _BASIC_STEPS - present_steps

    issues: list[str] = []
    if "cleanser" in missing_basic:
        issues.append("No cleanser in routine — cleansing is a foundational step.")
    if "moisturizer" in missing_basic:
        issues.append("No moisturizer — hydration supports skin barrier health.")
    if "sunscreen" in missing_basic:
        issues.append("No sunscreen — daily SPF is essential for skin protection.")

    return {
        "steps_present": sorted(present_steps),
        "missing_basic_steps": sorted(missing_basic),
        "issues": issues,
        "routine_complete": len(missing_basic) == 0,
        "disclaimer": (
            "AI-estimated routine analysis — not a clinical recommendation. "
            "Consult a dermatologist for a personalized routine."
        ),
    }


def build_routine_timeline(
    routine_history: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a timeline of routine changes from history records.

    Each record should have:
        - "date": str (ISO date)
        - "routine": list[dict] (routine items at that date)
        - "notes": str (optional)
    """
    sorted_history = sorted(routine_history, key=lambda r: r.get("date") or "")
    return {
        "timeline": sorted_history,
        "count": len(sorted_history),
        "disclaimer": "AI-estimated routine timeline based on user-reported data.",
    }
