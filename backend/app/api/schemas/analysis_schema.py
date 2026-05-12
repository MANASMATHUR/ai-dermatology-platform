"""analysis_schema.py — Pydantic request/response schemas for skin analysis API."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field, field_validator


# ── Request ───────────────────────────────────────────────────────────────────

class AnalysisRequestMetadata(BaseModel):
    user_id: str | None = None
    session_id: str | None = None
    device: str | None = None
    notes: str | None = None


# ── Module result schemas ─────────────────────────────────────────────────────

class QualityResult(BaseModel):
    pass_: bool = Field(alias="pass", default=False)
    quality_score: float | None = None
    blur_score: float | None = None
    brightness: float | None = None
    issues: list[str] = []

    model_config = {"populate_by_name": True}


class RecommendationStep(BaseModel):
    step: str
    ingredients: list[str]


class RoutineBlock(BaseModel):
    time: str   # "AM" or "PM"
    routine: list[RecommendationStep]


# ── Unified response ──────────────────────────────────────────────────────────

class SkinAnalysisResponse(BaseModel):
    request_id: str
    status: str
    disclaimer: str = "AI-estimated visual indicators — not a clinical or medical diagnosis."

    # Top-level scores
    acne_score: float | None = None
    pigmentation_score: float | None = None
    redness_score: float | None = None
    texture_score: float | None = None
    aging_score: float | None = None
    oiliness_score: float | None = None
    dryness_score: float | None = None

    skin_type: str | None = None
    fitzpatrick_type: str | None = None

    recommendation_summary: str | None = None
    recommendations: list[RoutineBlock] = []

    scan_quality: dict[str, Any] = {}
    modules: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    historical_context: int = 0

    timings_ms: dict[str, float] = {}
    total_processing_ms: float | None = None
    cached: bool = False

    model_config = {"extra": "allow"}


class AnalysisErrorResponse(BaseModel):
    request_id: str
    status: str = "error"
    reason: str
    detail: str | None = None
    disclaimer: str = "AI-estimated visual indicators — not a clinical or medical diagnosis."


# ── Realtime frame schemas ────────────────────────────────────────────────────

class FrameAnalysisResponse(BaseModel):
    event: str = "frame_result"
    frame_index: int
    pass_: bool = Field(alias="pass", default=False)
    quality_score: float = 0.0
    issues: list[str] = []
    guidance: list[str] = []
    face_detected: bool = False
    face_bbox: list[int] | None = None
    pose: dict[str, Any] = {}
    skin_analysis: dict[str, Any] = {}
    capture: dict[str, Any] = {}
    processing_ms: float | None = None
    disclaimer: str = "AI-estimated visual indicators — not a clinical or medical diagnosis."

    model_config = {"populate_by_name": True}


# ── Model status schemas ──────────────────────────────────────────────────────

class ModelInfo(BaseModel):
    name: str
    status: str          # "loaded" | "not_loaded" | "error"
    path: str | None = None
    note: str | None = None


class ModelStatusResponse(BaseModel):
    status: str          # "all_loaded" | "partial" | "none_loaded"
    models: list[ModelInfo]
    disclaimer: str = "Model availability does not affect safety — missing models use visual proxies."
