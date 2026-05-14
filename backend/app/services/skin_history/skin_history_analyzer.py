"""skin_history_analyzer.py — Orchestrate full skin history analysis from user data."""
from __future__ import annotations
from typing import Any

from .conflict_detector import detect_conflicts
from .active_overuse_detector import detect_overuse
from .product_reaction_memory import summarize_reactions
from .home_remedy_tracker import summarize_remedies, track_remedy
from .routine_timeline_analyzer import analyze_routine
from .prescription_timeline import build_prescription_timeline
from .progress_summary import generate_progress_summary
from .dermatologist_need_classifier import classify_dermatologist_need


def analyze_skin_history(
    issues: list[str] | None = None,
    products_used: list[dict[str, Any]] | None = None,
    reactions: list[dict[str, Any]] | None = None,
    home_remedies: list[str] | None = None,
    current_routine: list[dict[str, Any]] | None = None,
    prescriptions: list[dict[str, Any]] | None = None,
    scan_reports: list[dict[str, Any]] | None = None,
    active_usage: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Run the full skin history analysis pipeline.

    Args:
        issues: List of user-reported skin issues (strings).
        products_used: List of product dicts with "name", "ingredients" (optional).
        reactions: List of reaction records from product_reaction_memory.
        home_remedies: List of home remedy name strings.
        current_routine: List of routine step dicts.
        prescriptions: List of prescription dicts.
        scan_reports: List of prior scan report dicts.
        active_usage: List of active ingredient usage dicts for overuse check.

    Returns:
        JSON-safe analysis dict.
    """
    issues = issues or []
    products_used = products_used or []
    reactions = reactions or []
    home_remedies = home_remedies or []
    current_routine = current_routine or []
    prescriptions = prescriptions or []
    scan_reports = scan_reports or []
    active_usage = active_usage or []

    # Ingredient conflict check — collect all ingredient strings
    all_ingredients: list[str] = []
    for p in products_used:
        if isinstance(p.get("ingredients"), list):
            all_ingredients.extend(p["ingredients"])
        elif p.get("name"):
            all_ingredients.append(p["name"])
    conflicts = detect_conflicts(all_ingredients)

    # Active overuse
    overuse = detect_overuse(active_usage)

    # Reaction summary
    reaction_summary = summarize_reactions(reactions)

    # Home remedy tracking
    remedy_records = [track_remedy(r) for r in home_remedies]
    remedy_summary = summarize_remedies(remedy_records)

    # Routine analysis
    routine_analysis = analyze_routine(current_routine)

    # Prescription timeline
    rx_timeline = build_prescription_timeline(prescriptions)

    # Progress summary
    progress = generate_progress_summary(scan_reports)
    scan_trend = progress.get("trend")

    # Dermatologist need classification
    derm_need = classify_dermatologist_need(
        issues=issues,
        reactions=reactions,
        scan_trend=scan_trend,
        has_harmful_remedies=remedy_summary.get("escalate", False),
        active_overuse=overuse.get("overuse_detected", False),
    )

    return {
        "analysis_type": "AI-estimated skin history analysis",
        "medical_disclaimer": "Not a medical diagnosis.",
        "issues_reported": issues,
        "conflicts": conflicts,
        "active_overuse": overuse,
        "reaction_summary": reaction_summary,
        "remedy_summary": remedy_summary,
        "routine_analysis": routine_analysis,
        "prescription_timeline": rx_timeline,
        "progress": progress,
        "dermatologist_review": derm_need,
        "limitations": (
            "Analysis is based solely on user-reported data. "
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
        ),
    }
