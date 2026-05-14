"""skin_history_schema.py — Pydantic schemas for skin history API endpoints."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class ProductEntry(BaseModel):
    name: str
    ingredients: list[str] = []
    start_date: str | None = None
    end_date: str | None = None
    outcome: str | None = None  # "worked" | "irritated" | "neutral"


class ReactionEntry(BaseModel):
    product_name: str
    reaction: str
    severity: str = "mild"  # "mild" | "moderate" | "severe"
    date: str | None = None


class RoutineStep(BaseModel):
    step: str  # e.g. "cleanser", "moisturizer", "sunscreen"
    product: str | None = None
    frequency: str | None = None  # e.g. "daily", "AM", "PM"


class ActiveUsageEntry(BaseModel):
    ingredient: str
    frequency_per_week: int = Field(..., ge=0, le=14)


class PrescriptionEntry(BaseModel):
    medication: str
    prescribed_by: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    condition: str | None = None
    outcome: str | None = None


class SkinHistoryAnalyzeRequest(BaseModel):
    issues: list[str] = []
    products_used: list[ProductEntry] = []
    reactions: list[ReactionEntry] = []
    home_remedies: list[str] = []
    current_routine: list[RoutineStep] = []
    prescriptions: list[PrescriptionEntry] = []
    active_usage: list[ActiveUsageEntry] = []


class ProductReactionRequest(BaseModel):
    product_name: str
    reaction: str
    severity: str = "mild"
    date: str | None = None


class SkinHistoryAnalyzeResponse(BaseModel):
    analysis_type: str = "AI-estimated skin history analysis"
    medical_disclaimer: str = "Not a medical diagnosis."
    issues_reported: list[str] = []
    conflicts: dict[str, Any] = {}
    active_overuse: dict[str, Any] = {}
    reaction_summary: dict[str, Any] = {}
    remedy_summary: dict[str, Any] = {}
    routine_analysis: dict[str, Any] = {}
    prescription_timeline: dict[str, Any] = {}
    progress: dict[str, Any] = {}
    dermatologist_review: dict[str, Any] = {}
    limitations: str = ""

    model_config = {"extra": "allow"}
