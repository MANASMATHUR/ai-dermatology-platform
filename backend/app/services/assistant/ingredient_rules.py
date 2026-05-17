"""Ingredient safety and benefit rules for the assistant."""
from __future__ import annotations

from typing import Any


BENEFITS = {
    "niacinamide": "supports oil balance, barrier care, and pigmentation-looking uneven tone",
    "glycerin": "supports hydration",
    "panthenol": "supports barrier comfort",
    "hyaluronic acid": "supports hydration",
    "sodium hyaluronate": "supports hydration",
    "ceramide": "supports barrier care",
    "salicylic acid": "can help acne-prone or oily skin but can be drying if overused",
    "azelaic acid": "can support redness-looking and pigmentation-looking concerns if tolerated",
    "vitamin c": "can support pigmentation-looking uneven tone if tolerated",
    "ascorbic acid": "can support pigmentation-looking uneven tone if tolerated",
}

RISKS = {
    "fragrance": "can irritate sensitive or redness-prone skin",
    "parfum": "can irritate sensitive or redness-prone skin",
    "essential oil": "can irritate sensitive skin",
    "peppermint": "can irritate sensitive or redness-prone skin",
    "menthol": "can irritate sensitive or redness-prone skin",
    "eucalyptus": "can irritate sensitive skin",
    "alcohol denat": "can be drying or irritating, especially with sensitivity",
    "isopropyl myristate": "is a common acne-prone skin caution flag",
    "myristyl myristate": "is a common acne-prone skin caution flag",
    "coconut oil": "can be heavy for acne-prone skin",
    "cocoa butter": "can be heavy for acne-prone skin",
    "lanolin": "can bother some acne-prone or sensitive users",
}

STRONG_ACTIVES = ("retinol", "retinal", "glycolic acid", "lactic acid", "mandelic acid", "salicylic acid", "benzoyl peroxide")


def text_contains(text: str, terms: tuple[str, ...] | list[str] | set[str]) -> list[str]:
    lowered = text.lower()
    return [term for term in terms if term in lowered]


def ingredient_guidance(message: str, skin_profile: dict[str, Any]) -> tuple[list[str], list[str]]:
    concerns = {str(item).lower() for item in skin_profile.get("concerns", []) if item}
    sensitivity = str(skin_profile.get("sensitivity") or "").lower()
    good: list[str] = []
    bad: list[str] = []
    for ingredient, reason in BENEFITS.items():
        if ingredient in message.lower():
            good.append(f"{ingredient.title()}: {reason}.")
    for ingredient, reason in RISKS.items():
        if ingredient in message.lower():
            if sensitivity in {"medium", "high"} or concerns & {"acne", "redness", "sensitivity"}:
                bad.append(f"{ingredient.title()}: {reason}.")
            else:
                bad.append(f"{ingredient.title()}: patch test because it {reason}.")
    return good, bad

