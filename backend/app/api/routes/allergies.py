"""allergies.py — Allergy records routes."""
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.deps import get_current_user
from backend.app.api.schemas.allergy_schema import AllergyIn, AllergyOut
from backend.app.services.users import allergy_service

router = APIRouter(prefix="/api/v1/users/me/allergies", tags=["allergies"])


@router.get("", response_model=list[AllergyOut])
async def list_allergies(current_user: dict = Depends(get_current_user)):
    return await allergy_service.list_allergies(current_user["sub"])


@router.post("", response_model=AllergyOut, status_code=status.HTTP_201_CREATED)
async def add_allergy(body: AllergyIn, current_user: dict = Depends(get_current_user)):
    return await allergy_service.add_allergy(current_user["sub"], body.model_dump())


@router.delete("/{allergy_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_allergy(allergy_id: str, current_user: dict = Depends(get_current_user)):
    deleted = await allergy_service.delete_allergy(current_user["sub"], allergy_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Allergy not found")
