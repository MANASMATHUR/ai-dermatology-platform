from __future__ import annotations

from typing import Any

from backend.app.services.product_intelligence.ingredient_parser import normalize_ingredient

DISCLAIMER = "Ingredient-based skincare fit estimate. Not a medical diagnosis."

HYDRATION_BARRIER = (
    "glycerin",
    "hyaluronic acid",
    "sodium hyaluronate",
    "hydrolyzed hyaluronic acid",
    "panthenol",
    "allantoin",
    "ceramide",
    "squalane",
    "beta-glucan",
    "aloe",
    "dimethicone",
    "cholesterol",
    "fatty acid",
    "linoleic acid",
)
PIGMENTATION_SUPPORT = (
    "niacinamide",
    "vitamin c",
    "ascorbic acid",
    "ascorbyl glucoside",
    "licorice",
    "dipotassium glycyrrhizate",
    "alpha arbutin",
    "tranexamic acid",
    "azelaic acid",
    "kojic acid",
)
ACNE_OILY_SUPPORT = (
    "salicylic acid",
    "niacinamide",
    "zinc pca",
    "green tea",
    "centella",
    "sulfur",
)
AGING_SUPPORT = (
    "zinc oxide",
    "titanium dioxide",
    "avobenzone",
    "octocrylene",
    "peptide",
    "adenosine",
    "retinol",
    "retinal",
    "bakuchiol",
    "tocopherol",
    "antioxidant",
    "hyaluronic acid",
    "sodium hyaluronate",
    "panthenol",
)
IRRITATION_FLAGS = (
    "fragrance",
    "parfum",
    "essential oil",
    "alcohol denat",
    "denatured alcohol",
    "menthol",
    "peppermint",
    "eucalyptus",
    "glycolic acid",
    "lactic acid",
    "mandelic acid",
    "trichloroacetic acid",
    "retinol",
    "retinal",
)
COMEDOGENIC_FLAGS = (
    "coconut oil",
    "cocos nucifera oil",
    "cocoa butter",
    "theobroma cacao seed butter",
    "isopropyl myristate",
    "myristyl myristate",
    "lanolin",
    "wheat germ oil",
)


def analyze_product_match(ingredients: list[str], skin_profile: dict[str, Any]) -> dict[str, Any]:
    normalized = [normalize_ingredient(ingredient) for ingredient in ingredients]
    if not ingredients:
        return _unknown_response()

    profile = _profile_flags(skin_profile)
    scan = _scan_flags(skin_profile)

    barrier_matches = _matches(normalized, HYDRATION_BARRIER)
    pigmentation_matches = _matches(normalized, PIGMENTATION_SUPPORT)
    acne_matches = _matches(normalized, ACNE_OILY_SUPPORT)
    aging_matches = _matches(normalized, AGING_SUPPORT)
    irritation = _matches(normalized, IRRITATION_FLAGS)
    comedogenic = _matches(normalized, COMEDOGENIC_FLAGS)

    base_score = 50
    benefit_points = 0
    top_good: list[str] = []
    best_for: list[str] = []

    if profile["dryness"] or scan["dryness"]:
        points = min(len(set(barrier_matches)) * 6, 24)
        benefit_points += points
        if barrier_matches:
            best_for.append("dryness and barrier support")
            top_good.append(f"Hydration/barrier support from {', '.join(barrier_matches[:4])}.")
    elif barrier_matches:
        benefit_points += min(len(set(barrier_matches)) * 4, 14)
        best_for.append("general hydration support")

    if profile["pigmentation"] or scan["pigmentation"]:
        points = min(len(set(pigmentation_matches)) * 7, 28)
        benefit_points += points
        if pigmentation_matches:
            best_for.append("pigmentation and uneven-tone support")
            top_good.append(f"Tone-support ingredients found: {', '.join(pigmentation_matches[:4])}.")

    if profile["acne_oily"] or scan["acne"]:
        points = min(len(set(acne_matches)) * 7, 24)
        benefit_points += points
        if acne_matches:
            best_for.append("oily or acne-prone skin support")
            top_good.append(f"Oil/acne-support ingredients found: {', '.join(acne_matches[:4])}.")

    if profile["aging"] or scan["aging"]:
        points = min(len(set(aging_matches)) * 5, 20)
        benefit_points += points
        if aging_matches:
            best_for.append("aging and fine-line support")
            top_good.append(f"Aging-support ingredients found: {', '.join(aging_matches[:4])}.")

    sensitivity_penalty, sensitivity_reasons = _sensitivity_penalty(irritation, profile["sensitivity"], scan["redness"])
    comedogenic_penalty, comedogenic_reasons = _comedogenic_penalty(comedogenic, profile["acne_oily"] or scan["acne"])
    risk_penalty = 0
    top_bad: list[str] = []
    top_bad.extend(sensitivity_reasons)
    top_bad.extend(comedogenic_reasons)

    if profile["dryness"] or scan["dryness"]:
        dryness_penalty = _dryness_penalty(normalized)
        risk_penalty += dryness_penalty
        if dryness_penalty:
            top_bad.append("Dry/barrier profile conflicts with drying alcohol, harsh surfactants, or too many exfoliating acids.")

    routine_fit = _routine_fit(normalized)
    routine_penalty = 8 if routine_fit in {"night", "weekly"} and profile["sensitivity"] == "high" and irritation else 0
    scan_adjustment = _scan_adjustment(scan, barrier_matches, pigmentation_matches, acne_matches, irritation, comedogenic)

    final_score = _clamp_score(
        base_score + benefit_points - risk_penalty - sensitivity_penalty - comedogenic_penalty - routine_penalty + scan_adjustment
    )
    score_label, verdict = _score_label(final_score)

    who_should_avoid = _who_should_avoid(profile, scan, irritation, comedogenic, final_score)
    who_should_use = _who_should_use(best_for, final_score)
    not_good_for = who_should_avoid[:]
    if not top_good and final_score >= 75:
        top_good.append("Ingredient list fits your profile without major conflict flags.")
    if not top_bad and final_score < 75:
        top_bad.append("This formula has limited direct benefit for your stated concerns.")

    return {
        "match_score": final_score,
        "score_label": score_label,
        "verdict": verdict,
        "skin_match": {
            "overall_score": final_score,
            "skin_type_fit": _fit_score(final_score, profile["skin_type_known"]),
            "concern_fit": _fit_score(base_score + benefit_points - risk_penalty, bool(profile["concerns"])),
            "sensitivity_fit": _fit_score(100 - sensitivity_penalty * 3, profile["sensitivity"] != "unknown"),
            "routine_fit_score": _routine_fit_score(routine_fit, routine_penalty),
            "scan_fit_score": _fit_score(final_score + scan_adjustment, scan["has_scan"]) if scan["has_scan"] else None,
        },
        "score_breakdown": {
            "base_score": base_score,
            "benefit_points": benefit_points,
            "risk_penalty": risk_penalty,
            "sensitivity_penalty": sensitivity_penalty,
            "comedogenic_penalty": comedogenic_penalty,
            "routine_penalty": routine_penalty,
            "scan_adjustment": scan_adjustment,
            "final_score": final_score,
        },
        "top_reasons_good": top_good[:5],
        "top_reasons_bad": top_bad[:5],
        "who_should_use": who_should_use,
        "who_should_avoid": who_should_avoid,
        "best_for": best_for,
        "not_good_for": not_good_for,
        "confidence": 0.9,
        "beneficial_ingredients": sorted(set(barrier_matches + pigmentation_matches + acne_matches + aging_matches)),
        "safe_structural_ingredients": _safe_structural_ingredients(ingredients, barrier_matches + pigmentation_matches + acne_matches + aging_matches, irritation + comedogenic),
        "caution_flags": sorted(set(irritation + comedogenic)),
        "avoid_reasons": top_bad[:5],
        "comedogenic_flags": sorted(set(comedogenic)),
        "irritation_flags": sorted(set(irritation)),
        "suitable_skin_types": who_should_use,
        "targets": best_for,
        "routine_fit": routine_fit,
        "explanation": _direct_explanation(score_label, final_score, top_good, top_bad, profile),
    }


def _unknown_response() -> dict[str, Any]:
    return {
        "match_score": None,
        "score_label": "Unknown",
        "verdict": "unknown",
        "skin_match": {
            "overall_score": None,
            "skin_type_fit": 0,
            "concern_fit": 0,
            "sensitivity_fit": 0,
            "routine_fit_score": 0,
            "scan_fit_score": None,
        },
        "score_breakdown": {
            "base_score": 0,
            "benefit_points": 0,
            "risk_penalty": 0,
            "sensitivity_penalty": 0,
            "comedogenic_penalty": 0,
            "routine_penalty": 0,
            "scan_adjustment": 0,
            "final_score": 0,
        },
        "top_reasons_good": [],
        "top_reasons_bad": ["Ingredients are needed before scoring this product."],
        "who_should_use": [],
        "who_should_avoid": [],
        "best_for": [],
        "not_good_for": [],
        "confidence": 0.0,
        "beneficial_ingredients": [],
        "safe_structural_ingredients": [],
        "caution_flags": [],
        "avoid_reasons": [],
        "comedogenic_flags": [],
        "irritation_flags": [],
        "suitable_skin_types": [],
        "targets": [],
        "routine_fit": "unknown",
        "explanation": "Ingredients are needed before scoring this product.",
    }


def _profile_flags(skin_profile: dict[str, Any]) -> dict[str, Any]:
    concerns = {str(item).lower() for item in skin_profile.get("concerns", []) if item}
    skin_type = str(skin_profile.get("skin_type") or skin_profile.get("skinType") or "").lower()
    sensitivity = str(skin_profile.get("sensitivity") or "").lower() or "unknown"
    return {
        "concerns": concerns,
        "skin_type_known": skin_type not in {"", "unknown"},
        "skin_type": skin_type or "unknown",
        "sensitivity": sensitivity,
        "acne_oily": "acne" in concerns or "pores" in concerns or "oily" in skin_type or "acne" in skin_type,
        "pigmentation": "pigmentation" in concerns or "dark spots" in concerns or "uneven tone" in concerns,
        "dryness": "dryness" in concerns or "dry" in skin_type or "barrier" in concerns,
        "aging": "aging" in concerns or "fine lines" in concerns,
    }


def _scan_flags(skin_profile: dict[str, Any]) -> dict[str, Any]:
    scan = skin_profile.get("latest_scan") if isinstance(skin_profile.get("latest_scan"), dict) else {}
    text = str(scan).lower()
    return {
        "has_scan": bool(scan or skin_profile.get("latest_scan_id")),
        "acne": any(term in text for term in ("acne", "blemish", "pore")),
        "pigmentation": any(term in text for term in ("pigmentation", "dark spot", "uneven")),
        "aging": any(term in text for term in ("aging", "fine", "wrinkle")),
        "dryness": any(term in text for term in ("dry", "hydration", "barrier")),
        "redness": any(term in text for term in ("redness", "irritation", "sensitive")),
    }


def _matches(ingredients: list[str], rules: tuple[str, ...]) -> list[str]:
    matches: list[str] = []
    for rule in rules:
        if any(rule in ingredient for ingredient in ingredients):
            matches.append(rule)
    return sorted(set(matches))


def _sensitivity_penalty(irritation: list[str], sensitivity: str, scan_redness: bool) -> tuple[int, list[str]]:
    if sensitivity not in {"medium", "high", "sensitive"} and not scan_redness:
        return 0, []
    penalty = 0
    reasons: list[str] = []
    joined = " ".join(irritation)
    if "fragrance" in joined or "parfum" in joined:
        penalty += 15
        reasons.append("Fragrance/parfum is a clear irritation risk for sensitive skin.")
    if "essential oil" in joined:
        penalty += 12
        reasons.append("Essential oils may bother sensitive or redness-prone skin.")
    if "alcohol denat" in joined or "denatured alcohol" in joined:
        penalty += 12
        reasons.append("Drying alcohol conflicts with sensitive or barrier-weakened skin.")
    if any(term in joined for term in ("menthol", "peppermint", "eucalyptus")):
        penalty += 15
        reasons.append("Menthol, peppermint, or eucalyptus is risky for sensitive skin.")
    strong_acids = [item for item in irritation if "acid" in item]
    if strong_acids:
        penalty += min(len(strong_acids) * 10, 20)
        reasons.append("Strong exfoliating acids add irritation risk.")
    if any(term in joined for term in ("retinol", "retinal")) and sensitivity in {"medium", "high", "sensitive"}:
        penalty += 10
        reasons.append("Retinol/retinal needs caution for sensitive or beginner routines.")
    return penalty, reasons


def _comedogenic_penalty(comedogenic: list[str], acne_oily: bool) -> tuple[int, list[str]]:
    if not acne_oily:
        return 0, []
    weights = {
        "coconut oil": 18,
        "cocos nucifera oil": 18,
        "cocoa butter": 14,
        "theobroma cacao seed butter": 14,
        "isopropyl myristate": 22,
        "myristyl myristate": 18,
        "lanolin": 12,
        "wheat germ oil": 12,
    }
    penalty = sum(weights.get(item, 10) for item in comedogenic)
    if len(comedogenic) >= 2:
        penalty += 8
    reasons = [f"Comedogenic flags conflict with acne/oily concerns: {', '.join(comedogenic)}."] if comedogenic else []
    return penalty, reasons


def _dryness_penalty(normalized: list[str]) -> int:
    text = " ".join(normalized)
    penalty = 0
    if "alcohol denat" in text or "denatured alcohol" in text:
        penalty += 15
    acid_count = sum(1 for acid in ("glycolic acid", "lactic acid", "mandelic acid", "salicylic acid") if acid in text)
    if acid_count >= 2:
        penalty += 12
    if any(term in text for term in ("sodium lauryl sulfate", "ammonium lauryl sulfate")):
        penalty += 10
    return penalty


def _scan_adjustment(scan: dict[str, Any], barrier: list[str], pigmentation: list[str], acne: list[str], irritation: list[str], comedogenic: list[str]) -> int:
    adjustment = 0
    if scan["dryness"] and barrier:
        adjustment += 6
    if scan["pigmentation"] and pigmentation:
        adjustment += 6
    if scan["acne"] and acne:
        adjustment += 5
    if scan["redness"] and irritation:
        adjustment -= 8
    if scan["acne"] and comedogenic:
        adjustment -= 8
    return adjustment


def _routine_fit(normalized: list[str]) -> str:
    text = " ".join(normalized)
    if any(term in text for term in ("zinc oxide", "titanium dioxide", "avobenzone", "spf", "sunscreen")):
        return "morning"
    if any(term in text for term in ("retinol", "retinal", "retinoid", "glycolic acid", "lactic acid", "mandelic acid")):
        return "night"
    if "mask" in text:
        return "weekly/night"
    if any(term in text for term in ("cleanser", "cocamidopropyl betaine", "sodium cocoyl")):
        return "morning/night"
    if any(term in text for term in ("glycerin", "ceramide", "dimethicone", "squalane", "moisturizer", "cream")):
        return "morning/night"
    return "unknown"


def _score_label(score: int) -> tuple[str, str]:
    if score >= 90:
        return "Excellent", "excellent_match"
    if score >= 75:
        return "Good", "good_match"
    if score >= 55:
        return "Mixed", "mixed_match"
    if score >= 35:
        return "Risky", "risky_match"
    return "Bad", "bad_match"


def _direct_explanation(label: str, score: int, good: list[str], bad: list[str], profile: dict[str, Any]) -> str:
    concerns = ", ".join(sorted(profile["concerns"])) or "your stated skin profile"
    if label == "Excellent":
        return f"This is an excellent match for {concerns} because it has strong helpful ingredients and no major conflict flags found."
    if label == "Good":
        return f"This is a good match for {concerns}. {good[0] if good else 'It supports your routine without major flags.'}"
    if label == "Mixed":
        return f"This is a mixed match. {good[0] if good else 'It has some useful signals.'} {bad[0] if bad else 'It is not a clear top match.'}"
    if label == "Risky":
        return f"This is risky for your skin profile. {bad[0] if bad else 'The formula has conflict flags for your concerns.'}"
    return f"This is a bad match for your skin profile. {bad[0] if bad else 'The formula conflicts with your stated concerns.'}"


def _safe_structural_ingredients(ingredients: list[str], helpful: list[str], caution: list[str]) -> list[str]:
    excluded = set(helpful + caution)
    return [ingredient for ingredient in ingredients if normalize_ingredient(ingredient) not in excluded][:25]


def _who_should_use(best_for: list[str], score: int) -> list[str]:
    if score < 55:
        return []
    return best_for or ["skin profiles without matching irritation or clogging concerns"]


def _who_should_avoid(profile: dict[str, Any], scan: dict[str, Any], irritation: list[str], comedogenic: list[str], score: int) -> list[str]:
    avoid: list[str] = []
    if irritation and (profile["sensitivity"] in {"medium", "high", "sensitive"} or scan["redness"]):
        avoid.append("sensitive or redness-prone skin")
    if comedogenic and (profile["acne_oily"] or scan["acne"]):
        avoid.append("acne-prone or oily skin")
    if score < 35:
        avoid.append("your current skin profile")
    return avoid


def _fit_score(value: int, known: bool) -> int:
    if not known:
        return 50
    return _clamp_score(value)


def _routine_fit_score(routine_fit: str, penalty: int) -> int:
    if routine_fit == "unknown":
        return 50
    return _clamp_score(85 - penalty)


def _clamp_score(value: int) -> int:
    return max(0, min(100, int(round(value))))
