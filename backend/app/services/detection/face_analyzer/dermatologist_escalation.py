"""dermatologist_escalation.py — Rule-based escalation trigger for severe visual indicators."""
from __future__ import annotations
from typing import Any

# Thresholds that trigger escalation
_ESCALATION_RULES: list[tuple[str, str, float, str]] = [
    # (indicator_path_dot, label, threshold, reason)
    ("acne.severity_score",       "acne",        0.75, "Severe acne-like visual indicators detected."),
    ("redness.redness_score",     "redness",     0.80, "High redness/inflammation-like visual indicators."),
    ("redness.barrier_damage_score", "barrier",  0.75, "Possible skin barrier disruption indicators."),
    ("pigmentation.pigmentation_score", "pigmentation", 0.85, "Significant pigmentation irregularity detected."),
    ("aging.aging_score",         "aging",       0.85, "Significant aging visual indicators detected."),
]

_KEYWORD_ESCALATION = [
    "suspicious_mole", "bleeding", "burn", "infection", "allergic_reaction",
    "steroid_misuse", "sudden_rash", "swelling",
]


def check_escalation(indicators: dict[str, Any]) -> dict[str, Any]:
    """
    Evaluate merged indicators against escalation rules.

    Args:
        indicators: Merged indicators dict from visual_indicator_merger.

    Returns:
        JSON-safe dict: {"needed": bool, "reason": str | None, "triggers": list[str]}
    """
    triggers: list[str] = []

    # Score-based rules
    for path, label, threshold, reason in _ESCALATION_RULES:
        keys = path.split(".")
        val = indicators
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                val = None
                break
        if isinstance(val, (int, float)) and val >= threshold:
            triggers.append(f"{label}: {reason}")

    # Keyword-based rules (flags in issues lists)
    issues = indicators.get("issues", [])
    if isinstance(issues, list):
        for kw in _KEYWORD_ESCALATION:
            if kw in issues:
                triggers.append(f"flag:{kw}")

    needed = len(triggers) > 0
    return {
        "needed": needed,
        "reason": triggers[0] if triggers else None,
        "triggers": triggers,
        "message": (
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
            if needed else None
        ),
    }
