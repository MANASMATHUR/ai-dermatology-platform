"""conflict_detector.py — Detect possible ingredient conflicts in a product routine."""
from __future__ import annotations
from typing import Any

# Known ingredient pairs that may conflict when used together
# Format: (ingredient_a_keyword, ingredient_b_keyword, explanation)
_CONFLICT_RULES: list[tuple[str, str, str]] = [
    ("retinol", "aha", "Retinol + AHA may cause over-exfoliation and irritation."),
    ("retinol", "bha", "Retinol + BHA may cause over-exfoliation and irritation."),
    ("retinol", "vitamin c", "Retinol + Vitamin C can destabilize each other; use at different times."),
    ("benzoyl peroxide", "retinol", "Benzoyl peroxide can oxidize and deactivate retinol."),
    ("benzoyl peroxide", "vitamin c", "Benzoyl peroxide may oxidize Vitamin C."),
    ("aha", "bha", "Combining multiple exfoliants may over-exfoliate sensitive skin."),
    ("niacinamide", "vitamin c", "High concentrations together may reduce efficacy; generally safe at low doses."),
    ("salicylic acid", "glycolic acid", "Multiple acids together may cause irritation."),
]


def _normalize(text: str) -> str:
    return text.lower().strip()


def detect_conflicts(
    ingredients_or_products: list[str],
) -> dict[str, Any]:
    """
    Detect possible ingredient conflicts in a list of ingredient names or product descriptions.

    Args:
        ingredients_or_products: List of ingredient names or product descriptions.

    Returns:
        JSON-safe dict with conflicts list and guidance.
    """
    normalized = [_normalize(i) for i in ingredients_or_products]
    conflicts: list[dict[str, str]] = []

    for a, b, explanation in _CONFLICT_RULES:
        has_a = any(a in n for n in normalized)
        has_b = any(b in n for n in normalized)
        if has_a and has_b:
            conflicts.append({
                "ingredient_a": a,
                "ingredient_b": b,
                "explanation": explanation,
                "severity": "moderate",
            })

    return {
        "conflicts_found": len(conflicts),
        "conflicts": conflicts,
        "safe": len(conflicts) == 0,
        "disclaimer": (
            "AI-estimated ingredient conflict check based on general guidelines. "
            "Consult a dermatologist before changing your routine."
        ),
    }
