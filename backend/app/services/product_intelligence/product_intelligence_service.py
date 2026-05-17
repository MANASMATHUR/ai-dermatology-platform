from __future__ import annotations

from typing import Any

from backend.app.services.product_intelligence.product_matcher import DISCLAIMER, analyze_product_match
from backend.app.services.product_intelligence.product_search import IngredientSearchMatch


def build_analysis_response(
    *,
    product_name: str | None,
    brand: str | None,
    source_url: str | None,
    source_domain: str | None,
    image_url: str | None = None,
    price: str | None = None,
    currency: str | None = None,
    ingredients: list[str],
    skin_profile: dict[str, Any],
    extraction_status: str,
    search_status: str,
    ingredient_source: dict[str, Any],
) -> dict[str, Any]:
    analysis = analyze_product_match(ingredients, skin_profile)
    source_confidence = ingredient_source.get("confidence")
    if isinstance(source_confidence, (int, float)) and source_confidence < 0.55 and analysis.get("match_score") is not None:
        capped_score = min(int(analysis["match_score"]), 65)
        label, verdict = _score_label(capped_score)
        analysis["match_score"] = capped_score
        analysis["score_label"] = label
        analysis["verdict"] = verdict
        analysis["confidence"] = min(float(analysis.get("confidence", 0.8)), float(source_confidence))
        analysis["score_breakdown"]["final_score"] = capped_score
        analysis["skin_match"]["overall_score"] = capped_score
        analysis["top_reasons_bad"] = [
            "Ingredient source confidence is low, so this score is capped until ingredients are confirmed.",
            *analysis.get("top_reasons_bad", []),
        ][:5]
    return {
        "success": True,
        "status": "success" if ingredients else "needs_manual_ingredients",
        "product": {
            "name": product_name,
            "brand": brand,
            "source_url": source_url,
            "source_domain": source_domain,
            "image_url": image_url,
            "price": price,
            "currency": currency,
        },
        "ingredient_extraction_status": extraction_status if ingredients else "manual_required",
        "search_status": search_status,
        "ingredient_source": ingredient_source,
        "ingredient_quality_score": ingredient_source.get("quality_score"),
        "requires_manual_ingredients": not bool(ingredients),
        "ingredients": ingredients,
        "good_for": analysis["beneficial_ingredients"],
        "good_ingredients": analysis["beneficial_ingredients"],
        "risky_ingredients": analysis["caution_flags"],
        **analysis,
        "disclaimer": DISCLAIMER,
    }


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


def build_search_result(
    *,
    match: IngredientSearchMatch,
    skin_profile: dict[str, Any],
) -> dict[str, Any]:
    parsed = match.parsed_page
    return build_analysis_response(
        product_name=parsed.product_name,
        brand=parsed.brand,
        source_url=parsed.source_url,
        source_domain=parsed.source_domain,
        image_url=parsed.image_url,
        price=parsed.price,
        currency=parsed.currency,
        ingredients=match.ingredients,
        skin_profile=skin_profile,
        extraction_status="from_online_search",
        search_status="searched_found",
        ingredient_source={
            "type": "online_search",
            "url": parsed.source_url,
            "domain": parsed.source_domain,
            "confidence": round(match.score, 3),
            "matched_query": match.matched_query,
            "quality_score": round(match.ingredient_quality_score, 3),
        },
    )


def manual_required_response(
    *,
    product_name: str | None,
    brand: str | None,
    source_url: str | None,
    source_domain: str | None,
    image_url: str | None = None,
    price: str | None = None,
    currency: str | None = None,
    explanation: str,
    source_confidence: float,
    search_status: str = "not_found",
) -> dict[str, Any]:
    return {
        "success": True,
        "status": "needs_manual_ingredients",
        "product": {
            "name": product_name,
            "brand": brand,
            "source_url": source_url,
            "source_domain": source_domain,
            "image_url": image_url,
            "price": price,
            "currency": currency,
        },
        "ingredient_extraction_status": "manual_required",
        "search_status": "searched_not_found" if search_status == "not_found" else search_status,
        "ingredient_source": {
            "type": "not_found",
            "url": None,
            "domain": source_domain,
            "confidence": round(source_confidence, 3),
            "matched_query": None,
        },
        "requires_manual_ingredients": True,
        "ingredients": [],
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
        "good_for": [],
        "good_ingredients": [],
        "risky_ingredients": [],
        "beneficial_ingredients": [],
        "safe_structural_ingredients": [],
        "caution_flags": [],
        "avoid_reasons": [],
        "comedogenic_flags": [],
        "irritation_flags": [],
        "suitable_skin_types": [],
        "targets": [],
        "routine_fit": "unknown",
        "explanation": explanation,
        "disclaimer": DISCLAIMER,
    }
