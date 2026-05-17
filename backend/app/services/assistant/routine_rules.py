"""Routine conflict and ordering rules."""
from __future__ import annotations

from typing import Any

from backend.app.services.assistant.ingredient_rules import STRONG_ACTIVES, text_contains


ROUTINE_ORDER = ["cleanser", "toner", "essence", "serum", "treatment", "moisturizer", "sunscreen", "mask"]


def routine_conflicts(message: str, routine_items: list[Any], skin_profile: dict[str, Any]) -> list[str]:
    text = " ".join([message, *[str(item) for item in routine_items]]).lower()
    found = set(text_contains(text, STRONG_ACTIVES))
    warnings: list[str] = []
    exfoliants = found & {"glycolic acid", "lactic acid", "mandelic acid", "salicylic acid"}
    retinoids = found & {"retinol", "retinal"}
    if retinoids and exfoliants:
        warnings.append("Do not stack retinoids and exfoliating acids on the same night. That is too harsh for many users.")
    if "benzoyl peroxide" in found and retinoids:
        warnings.append("Avoid layering benzoyl peroxide with retinoids unless a dermatologist specifically told you to.")
    sensitivity = str(skin_profile.get("sensitivity") or "").lower()
    if sensitivity in {"medium", "high"} and len(found) >= 2:
        warnings.append("Your sensitivity is not low, so keep strong actives separated and introduce only one change at a time.")
    return warnings


def routine_order_advice() -> str:
    return "Use this order: cleanser, toner or essence if you use one, serum or treatment, moisturizer, then sunscreen in the morning."

