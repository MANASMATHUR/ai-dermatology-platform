"""face_scan_schema.py — Pydantic schemas for face scan quality and analysis endpoints."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field


class QualityCheckRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG image")


class PrepareRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG image")
    apply_illumination_correction: bool = True
    apply_white_balance: bool = True
    apply_shadow_removal: bool = False


class GuidanceResult(BaseModel):
    primary_message: str
    messages: list[str]
    codes: list[str]
    ready: bool


class QualityCheckResponse(BaseModel):
    success: bool
    quality_score: float
    pass_: bool = Field(alias="pass", default=False)
    face_detected: bool
    face_bbox: list[int] | None = None
    face_confidence: float | None = None
    blur_score: float | None = None
    lighting: dict[str, Any] = {}
    pose: dict[str, Any] = {}
    occlusion: dict[str, Any] = {}
    issues: list[str] = []
    guidance: GuidanceResult | None = None
    landmark_count: int = 0
    disclaimer: str = "Not a medical diagnosis."

    model_config = {"populate_by_name": True}


class PrepareResponse(BaseModel):
    success: bool
    preprocessing_applied: dict[str, bool]
    compression: dict[str, Any] = {}
    face_detected: bool
    face_bbox: list[int] | None = None
    skin_tone_calibration: dict[str, Any] = {}
    quality_after_preprocessing: dict[str, Any] = {}
    image_shape: list[int] = []
    disclaimer: str = "Not a medical diagnosis."


class FaceAnalysisRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG face image")
    user_id: str | None = None
    session_id: str | None = None


class DermatologistEscalation(BaseModel):
    needed: bool
    reason: str | None = None
    message: str | None = None


class FaceAnalysisResponse(BaseModel):
    analysis_type: str = "AI-estimated visual indicators"
    medical_disclaimer: str = "Not a medical diagnosis."
    confidence: float = 0.0
    quality: dict[str, Any] = {}
    face: dict[str, Any] = {}
    skin_tone: dict[str, Any] = {}
    regions: dict[str, Any] = {}
    indicators: dict[str, Any] = {}
    heatmaps: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    recommendations: list[str] = []
    dermatologist_escalation: DermatologistEscalation = Field(
        default_factory=lambda: DermatologistEscalation(needed=False)
    )
    request_id: str | None = None
    processing_ms: float | None = None
    status: str = "complete"

    model_config = {"extra": "allow"}
