"""
skincare_routine_generator.py
==============================
Rule-based skincare routine recommendation engine.

Generates personalised AM/PM routine suggestions from analysis scores.
All outputs are AI-estimated suggestions — not medical advice.
"""
from __future__ import annotations
from typing import Any


# ── Ingredient knowledge base ─────────────────────────────────────────────────

_INGREDIENTS: dict[str, dict[str, Any]] = {
    "niacinamide":      {"targets": ["pigmentation", "redness", "oiliness", "pores"], "step": "serum",    "am": True,  "pm": True},
    "salicylic_acid":   {"targets": ["acne", "oiliness", "pores"],                    "step": "cleanser", "am": True,  "pm": True},
    "benzoyl_peroxide": {"targets": ["acne"],                                          "step": "treatment","am": False, "pm": True},
    "retinol":          {"targets": ["aging", "texture", "pigmentation"],              "step": "serum",    "am": False, "pm": True},
    "vitamin_c":        {"targets": ["pigmentation", "redness", "aging"],              "step": "serum",    "am": True,  "pm": False},
    "hyaluronic_acid":  {"targets": ["dryness", "texture"],                            "step": "serum",    "am": True,  "pm": True},
    "ceramides":        {"targets": ["dryness", "barrier"],                            "step": "moisturiser","am": True,"pm": True},
    "azelaic_acid":     {"targets": ["redness", "pigmentation", "acne"],               "step": "treatment","am": True,  "pm": True},
    "glycolic_acid":    {"targets": ["texture", "aging", "pigmentation"],              "step": "treatment","am": False, "pm": True},
    "spf_50":           {"targets": ["pigmentation", "aging", "uv"],                   "step": "sunscreen","am": True,  "pm": False},
    "centella_asiatica":{"targets": ["redness", "barrier", "sensitivity"],             "step": "serum",    "am": True,  "pm": True},
    "kojic_acid":       {"targets": ["pigmentation"],                                  "step": "treatment","am": False, "pm": True},
    "peptides":         {"targets": ["aging", "elasticity"],                           "step": "serum",    "am": True,  "pm": True},
}

# Fitzpatrick-aware ingredient cautions
_FITZPATRICK_CAUTIONS: dict[str, list[str]] = {
    "I":   ["retinol"],
    "II":  [],
    "III": [],
    "IV":  ["glycolic_acid", "benzoyl_peroxide"],
    "V":   ["glycolic_acid", "benzoyl_peroxide", "retinol"],
    "VI":  ["glycolic_acid", "benzoyl_peroxide", "retinol"],
}

# Conflict pairs (do not use together in same routine step)
_CONFLICTS: list[tuple[str, str]] = [
    ("retinol", "vitamin_c"),
    ("retinol", "glycolic_acid"),
    ("salicylic_acid", "glycolic_acid"),
    ("benzoyl_peroxide", "retinol"),
]


# ── Score thresholds ──────────────────────────────────────────────────────────

_THRESHOLDS = {
    "acne":         0.3,
    "pigmentation": 0.3,
    "redness":      0.3,
    "aging":        0.35,
    "dryness":      0.4,
    "oiliness":     0.4,
    "texture":      0.5,   # low texture_score = rough skin
}


def _concern_active(score: float | None, key: str) -> bool:
    if score is None:
        return False
    threshold = _THRESHOLDS.get(key, 0.3)
    # texture_score is inverted (1=smooth, 0=rough)
    if key == "texture":
        return score < threshold
    return score >= threshold


# ── Core engine ───────────────────────────────────────────────────────────────

def generate_routine(analysis: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a personalised AM/PM skincare routine from analysis scores.

    Args:
        analysis: Dict with keys: acne_score, pigmentation_score, redness_score,
                  texture_score, aging_score, skin_type, fitzpatrick_type,
                  oiliness_score, dryness_score.

    Returns:
        JSON-safe recommendation dict.
    """
    acne        = analysis.get("acne_score")
    pig         = analysis.get("pigmentation_score")
    red         = analysis.get("redness_score")
    tex         = analysis.get("texture_score")
    aging       = analysis.get("aging_score")
    skin_type   = analysis.get("skin_type", "unknown")
    fitz        = analysis.get("fitzpatrick_type", "III")
    oiliness    = analysis.get("oiliness_score")
    dryness     = analysis.get("dryness_score")

    cautions = set(_FITZPATRICK_CAUTIONS.get(fitz or "III", []))

    # Determine active concerns
    concerns: list[str] = []
    if _concern_active(acne, "acne"):
        concerns.append("acne")
    if _concern_active(pig, "pigmentation"):
        concerns.append("pigmentation")
    if _concern_active(red, "redness"):
        concerns.append("redness")
    if _concern_active(aging, "aging"):
        concerns.append("aging")
    if _concern_active(dryness, "dryness"):
        concerns.append("dryness")
    if _concern_active(oiliness, "oiliness"):
        concerns.append("oiliness")
    if _concern_active(tex, "texture"):
        concerns.append("texture")

    # Select ingredients that target active concerns
    selected: set[str] = set()
    for name, info in _INGREDIENTS.items():
        if any(t in concerns for t in info["targets"]):
            if name not in cautions:
                selected.add(name)

    # Always include SPF and a base moisturiser
    selected.add("spf_50")
    if skin_type in ("dry", "normal", "unknown"):
        selected.add("ceramides")
    if skin_type in ("oily", "combination"):
        selected.add("niacinamide")

    # Resolve conflicts: keep the first of each conflicting pair
    for a, b in _CONFLICTS:
        if a in selected and b in selected:
            selected.discard(b)

    # Build AM / PM routines
    am_steps: dict[str, list[str]] = {}
    pm_steps: dict[str, list[str]] = {}

    for name in sorted(selected):
        info = _INGREDIENTS[name]
        step = info["step"]
        if info.get("am"):
            am_steps.setdefault(step, []).append(name)
        if info.get("pm"):
            pm_steps.setdefault(step, []).append(name)

    # Ordered routine steps
    _STEP_ORDER = ["cleanser", "treatment", "serum", "moisturiser", "sunscreen"]

    def _ordered(steps: dict[str, list[str]]) -> list[dict[str, Any]]:
        result = []
        for step in _STEP_ORDER:
            if step in steps:
                result.append({"step": step, "ingredients": steps[step]})
        return result

    am_routine = _ordered(am_steps)
    pm_routine = _ordered(pm_steps)

    # Summary sentence
    if concerns:
        concern_str = ", ".join(concerns)
        summary = f"Routine targeting: {concern_str}. Skin type: {skin_type}. Fitzpatrick: {fitz}."
    else:
        summary = f"Maintenance routine for {skin_type} skin (Fitzpatrick {fitz})."

    return {
        "recommendation_summary": summary,
        "concerns_identified": concerns,
        "skin_type": skin_type,
        "fitzpatrick_type": fitz,
        "recommendations": [
            {"time": "AM", "routine": am_routine},
            {"time": "PM", "routine": pm_routine},
        ],
        "ingredient_cautions": list(cautions),
        "disclaimer": "AI-estimated suggestions — not medical advice. Consult a dermatologist.",
    }
