"""medications.py — Medication records routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.medication_schema import MedicationIn, MedicationOut
from backend.app.services.users import medication_service

router = APIRouter(prefix="/api/v1/users/me/medications", tags=["medications"])


@router.get("", response_model=list[MedicationOut])
async def list_medications(current_user: dict = Depends(get_current_user)):
    return await medication_service.list_medications(current_user["sub"])


@router.post("", response_model=MedicationOut, status_code=status.HTTP_201_CREATED)
async def add_medication(body: MedicationIn, current_user: dict = Depends(get_current_user)):
    return await medication_service.add_medication(current_user["sub"], body.model_dump())


@router.delete("/{med_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_medication(med_id: str, current_user: dict = Depends(get_current_user)):
    deleted = await medication_service.delete_medication(current_user["sub"], med_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Medication not found")
