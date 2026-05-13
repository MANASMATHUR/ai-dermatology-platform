from __future__ import annotations
from pydantic import BaseModel


class AllergyIn(BaseModel):
    name: str
    severity: str = "unknown"  # mild, moderate, severe, unknown
    notes: str = ""


class AllergyOut(AllergyIn):
    id: str
    user_id: str
