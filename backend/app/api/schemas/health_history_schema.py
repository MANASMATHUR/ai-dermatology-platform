from __future__ import annotations
from pydantic import BaseModel


class HealthHistoryUpdate(BaseModel):
    hormonal_conditions: list[str] | None = None
    past_prescriptions: list[str] | None = None
    past_product_reactions: list[str] | None = None
    skin_journey_notes: str | None = None


class HealthHistoryOut(HealthHistoryUpdate):
    user_id: str
