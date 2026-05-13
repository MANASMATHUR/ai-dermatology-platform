from __future__ import annotations
from pydantic import BaseModel


class SkinProfileUpdate(BaseModel):
    skin_type: str | None = None          # oily, dry, combination, normal, sensitive
    skin_tone: str | None = None          # fitzpatrick I-VI estimate
    sensitivity_level: str | None = None  # low, medium, high
    acne_history: bool | None = None
    pigmentation_history: bool | None = None
    haircare_issues: list[str] | None = None
    product_preferences: list[str] | None = None
    concerns: list[str] | None = None


class SkinProfileOut(SkinProfileUpdate):
    user_id: str
