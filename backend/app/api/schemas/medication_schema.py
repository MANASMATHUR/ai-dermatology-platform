from __future__ import annotations
from pydantic import BaseModel


class MedicationIn(BaseModel):
    name: str
    dosage: str = ""
    frequency: str = ""
    notes: str = ""


class MedicationOut(MedicationIn):
    id: str
    user_id: str
