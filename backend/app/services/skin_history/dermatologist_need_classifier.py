"""dermatologist_need_classifier.py — Classify whether dermatologist review is recommended."""
from __future__ import annotations
from typing import Any

_ESCALATION_KEYWORDS = {
    "severe", "worsening", "spreading", "bleeding", "infected", "infection",
    "swelling", "burn", "allergic", "suspicious", "mole", "cyst", "nodule",
    "steroid", "prescription", "no improvement",
}

_ESCALATION_CONDITIONS = {
    "severe acne", "cystic acne", "nodular acne", "rosacea", "psoriasis",
    "eczema", "dermatitis", "melasma", "vitiligo", "suspicious lesion",
}


def classify_dermatologist_need(
    issues: list[str],
    reactions: list[dict[str, Any]] | None = None,
    scan_trend: str | None = None,
    has_harmful_remedies: bool = False,
    active_overuse: bool = False,
) -> dict[str, Any]:
    """
    Classify whether dermatologist review is recommended based on history signals.

    Args:
        issues: List of user-reported issue strings.
        reactions: List of reaction records (from product_reaction_memory).
        scan_trend: "improving" | "stable" | "worsening" | None.
        has_harmful_remedies: Whether harmful home remedies were detected.
        active_overuse: Whether active ingredient overuse was detected.

    Returns:
        JSON-safe classification dict.
    """
    triggers: list[str] = []

    # Keyword scan in issues
    for issue in issues:
        issue_lower = issue.lower()
        for kw in _ESCALATION_KEYWORDS:
            if kw in issue_lower:
                triggers.append(f"issue_keyword:{kw}")
                break
        for cond in _ESCALATION_CONDITIONS:
            if cond in issue_lower:
                triggers.append(f"condition:{cond}")
                break

    # Severe reactions
    if reactions:
        severe = [r for r in reactions if r.get("severity") == "severe"]
        if severe:
            triggers.append(f"severe_reactions:{len(severe)}")

    # Worsening trend
    if scan_trend == "worsening":
        triggers.append("scan_trend:worsening")

    # Harmful remedies
    if has_harmful_remedies:
        triggers.append("harmful_home_remedy_detected")

    # Active overuse
    if active_overuse:
        triggers.append("active_ingredient_overuse")

    needed = len(triggers) > 0
    return {
        "dermatologist_review_recommended": needed,
        "triggers": list(dict.fromkeys(triggers)),  # deduplicate
        "message": (
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
            if needed else
            "No immediate dermatologist review indicated based on available history."
        ),
        "disclaimer": "AI-estimated classification — not a medical diagnosis.",
    }
