from __future__ import annotations

from typing import Any, Literal

Priority = Literal["low", "medium", "high"]

_DISCLAIMER = "AI-estimated skincare guidance only. Not a medical diagnosis."


class SkincareRecommender:
    """Rule-based skincare guidance from AI-estimated visual indicators."""

    def recommend(self, context: dict[str, Any]) -> dict[str, Any]:
        acne = _as_dict(context.get("acne"))
        pigmentation = _as_dict(context.get("pigmentation"))
        aging = _as_dict(context.get("aging"))
        skin_tone = _as_dict(context.get("skin_tone"))
        climate = str(context.get("climate") or "").lower()

        acne_present = _has_acne_indicators(acne)
        pigmentation_present = _has_score_or_indicator(pigmentation)
        aging_present = _has_score_or_indicator(aging)
        skin_tone_present = bool(skin_tone.get("status") or skin_tone.get("fitzpatrick_estimate"))
        hot_humid = not climate or any(
            token in climate
            for token in ("india", "indian", "hot", "humid", "tropical", "monsoon")
        )

        cards: list[dict[str, Any]] = []
        cards.append(
            _card(
                "gentle_cleanser",
                "Use a gentle cleanser",
                "cleanser",
                "high",
                "morning and night",
                "A mild cleanser supports the skin barrier without stripping, "
                "which is useful when sensitivity is unknown.",
                "Avoid harsh scrubs or strong exfoliating cleansers, especially if skin feels irritated.",
            )
        )
        cards.append(
            _card(
                "barrier_moisturizer",
                "Use a non-comedogenic moisturizer",
                "moisturizer",
                "high",
                "morning and night",
                "Barrier support can reduce dryness and irritation while keeping "
                "the routine suitable for acne-prone or humid climates.",
                "Choose a lighter gel-cream texture in hot or humid weather if heavier creams feel greasy.",
            )
        )
        cards.append(
            _card(
                "broad_spectrum_sunscreen",
                "Apply broad-spectrum sunscreen",
                "sun_protection",
                "high",
                "every morning; reapply when outdoors",
                "Sun protection helps limit pigmentation-looking contrast and "
                "supports fine-line prevention across skin tones.",
                "Use a comfortable, non-comedogenic formula and avoid fairness or whitening claims.",
            )
        )

        if acne_present:
            cards.extend(
                [
                    _card(
                        "avoid_harsh_scrubs",
                        "Avoid harsh scrubs and over-cleansing",
                        "barrier_safety",
                        "high",
                        "daily",
                        "Acne-like visual indicators can worsen with friction and barrier disruption.",
                        "Do not layer multiple exfoliating acids or scrubs in the same routine.",
                    ),
                    _card(
                        "salicylic_acid_caution",
                        "Consider salicylic acid cautiously",
                        "active_ingredient",
                        "medium",
                        "night only, 1-2 times weekly at first",
                        "A low-strength over-the-counter salicylic acid product may help with clogged-pore appearance.",
                        "Patch test first; avoid if skin is irritated, very dry, "
                        "or you are already using several actives.",
                        ["very sensitive skin", "active irritation", "aspirin allergy"],
                    ),
                ]
            )

        if pigmentation_present:
            cards.extend(
                [
                    _card(
                        "pigmentation_sun_consistency",
                        "Prioritize consistent sun protection",
                        "pigmentation_support",
                        "high",
                        "daily",
                        "Pigmentation-like visual indicators are strongly affected "
                        "by sun exposure, especially in Indian UV conditions.",
                        "Avoid picking acne-like spots because friction and inflammation can make marks look darker.",
                    ),
                    _card(
                        "tone_support_ingredients",
                        "Use tone-supporting OTC ingredients carefully",
                        "active_ingredient",
                        "medium",
                        "morning or night depending on product instructions",
                        "Niacinamide, vitamin C, licorice extract, or azelaic-acid "
                        "products may support an even-looking tone.",
                        "Introduce one active at a time and stop if burning, rash, or persistent irritation occurs.",
                    ),
                ]
            )

        if aging_present:
            cards.extend(
                [
                    _card(
                        "hydrating_ingredients",
                        "Add hydrating ingredients",
                        "hydration",
                        "medium",
                        "morning and night",
                        "Glycerin or hyaluronic-acid products can improve the look of dehydration-related fine lines.",
                        "Apply to slightly damp skin and seal with moisturizer if skin feels dry.",
                    ),
                    _card(
                        "retinol_caution",
                        "Consider retinol only with caution",
                        "active_ingredient",
                        "low",
                        "night only, once weekly at first",
                        "Retinol can support fine-line appearance over time, but it is irritating for many people.",
                        "Patch test; avoid during pregnancy or breastfeeding unless "
                        "a doctor approves; do not combine with strong exfoliants.",
                        ["pregnancy", "breastfeeding", "active irritation", "eczema flare"],
                    ),
                ]
            )

        if skin_tone_present:
            cards.append(
                _card(
                    "tone_safe_language",
                    "Avoid whitening or fairness-focused products",
                    "skin_tone_safety",
                    "high",
                    "always",
                    "Skin tone estimates should guide comfort and sun-protection choices, not skin-lightening goals.",
                    "Avoid products that promise bleaching, fairness, or aggressive lightening.",
                )
            )

        if hot_humid:
            cards.append(
                _card(
                    "indian_climate_texture",
                    "Choose climate-comfortable textures",
                    "climate",
                    "medium",
                    "daily",
                        "Lightweight, non-comedogenic gels or lotions are often easier "
                        "to tolerate in hot, humid, or monsoon conditions.",
                    "If skin feels tight or flaky, do not skip moisturizer; switch texture instead.",
                )
            )

        cards = _unique_cards(cards)
        return {
            "recommendation_status": "generated",
            "recommendations": cards,
            "routine": _routine(acne_present, pigmentation_present, aging_present),
            "ingredient_guidance": _ingredient_guidance(acne_present, pigmentation_present, aging_present),
            "disclaimer": _DISCLAIMER,
        }


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _numeric(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _has_acne_indicators(section: dict[str, Any]) -> bool:
    details = _as_dict(section.get("details"))
    count = _numeric(
        section.get("lesion_like_count")
        or section.get("lesion_count")
        or details.get("lesion_like_count")
    )
    score = _numeric(section.get("score") or section.get("confidence"))
    return bool((count is not None and count > 0) or (score is not None and score > 0))


def _has_score_or_indicator(section: dict[str, Any]) -> bool:
    score = _numeric(
        section.get("score")
        or section.get("confidence")
        or section.get("affected_area_ratio")
    )
    if score is not None and score > 0:
        return True
    details = _as_dict(section.get("details"))
    return any(
        _numeric(details.get(key)) not in (None, 0)
        for key in ("affected_area_ratio", "line_density")
    )


def _card(
    card_id: str,
    title: str,
    category: str,
    priority: Priority,
    when: str,
    why: str,
    safety_note: str,
    avoid_if: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "title": title,
        "category": category,
        "priority": priority,
        "when": when,
        "why": why,
        "safety_note": safety_note,
        "avoid_if": avoid_if or [],
    }


def _unique_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for card in cards:
        card_id = str(card.get("id") or "")
        if not card_id or card_id in seen:
            continue
        seen.add(card_id)
        unique.append(card)
    return unique


def _routine(
    acne_present: bool,
    pigmentation_present: bool,
    aging_present: bool,
) -> dict[str, list[dict[str, Any]]]:
    morning = [
        {
            "step": 1,
            "name": "Cleanser",
            "description": "Use a gentle, non-stripping cleanser.",
            "optional": False,
        },
        {
            "step": 2,
            "name": "Moisturizer",
            "description": "Apply a non-comedogenic moisturizer suited to your climate.",
            "optional": False,
        },
        {
            "step": 3,
            "name": "Sunscreen",
            "description": "Use broad-spectrum sunscreen every morning.",
            "optional": False,
        },
    ]
    night = [
        {
            "step": 1,
            "name": "Cleanser",
            "description": "Cleanse gently to remove sunscreen and daily buildup.",
            "optional": False,
        },
        {
            "step": 2,
            "name": "Moisturizer",
            "description": "Support the skin barrier with a simple moisturizer.",
            "optional": False,
        },
    ]
    weekly: list[dict[str, Any]] = [
        {
            "step": 1,
            "name": "Patch test",
            "description": "Patch test any new active and introduce one product at a time.",
            "optional": False,
        }
    ]
    if acne_present:
        night.append(
            {
                "step": len(night) + 1,
                "name": "Optional salicylic acid",
                "description": "If tolerated, use a low-strength OTC salicylic acid product sparingly.",
                "optional": True,
            }
        )
    if pigmentation_present:
        morning.insert(
            2,
            {
                "step": 2,
                "name": "Optional tone-support serum",
                "description": "Use one gentle OTC option such as niacinamide or vitamin C if tolerated.",
                "optional": True,
            },
        )
        morning = [{**item, "step": index + 1} for index, item in enumerate(morning)]
    if aging_present:
        night.append(
            {
                "step": len(night) + 1,
                "name": "Optional retinol caution",
                "description": (
                    "Use only at night, start slowly, and avoid during pregnancy "
                    "or breastfeeding unless a doctor approves."
                ),
                "optional": True,
            }
        )
    return {"morning": morning, "night": night, "weekly": weekly}


def _ingredient_guidance(
    acne_present: bool,
    pigmentation_present: bool,
    aging_present: bool,
) -> dict[str, list[str]]:
    helpful = ["gentle cleanser", "non-comedogenic moisturizer", "broad-spectrum sunscreen", "glycerin"]
    caution = ["new actives one at a time", "fragrance if sensitive"]
    avoid = ["harsh scrubs", "fairness or whitening claims", "layering many actives"]
    if acne_present:
        caution.append("low-strength salicylic acid")
    if pigmentation_present:
        helpful.extend(["niacinamide", "vitamin C", "licorice extract", "azelaic-acid products"])
        avoid.append("picking acne-like spots")
    if aging_present:
        helpful.append("hyaluronic acid")
        caution.append("retinol at night only")
    return {
        "helpful": sorted(set(helpful)),
        "use_with_caution": sorted(set(caution)),
        "avoid_for_now": sorted(set(avoid)),
    }
