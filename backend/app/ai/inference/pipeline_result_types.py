"""Typed JSON-safe result contracts for the finalized GlowUp AI stack."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DISCLAIMER = (
    "AI-estimated visual indicators only; not a medical diagnosis. "
    "Consult a dermatologist for medical concerns."
)


@dataclass(slots=True)
class ModelStatus:
    status: str
    model_name: str
    weight_path: str | None = None
    message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out = {
            "status": self.status,
            "model_name": self.model_name,
            "weight_path": self.weight_path,
        }
        if self.message:
            out["message"] = self.message
        return out


@dataclass(slots=True)
class MaskArtifact:
    name: str
    url: str | None
    shape: list[int]
    source: str
    quality: float | None = None
    status: str = "available"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "url": self.url,
            "shape": self.shape,
            "source": self.source,
            "quality": self.quality,
            "status": self.status,
        }


@dataclass(slots=True)
class AnalysisReport:
    status: str
    method: str
    label: str
    confidence: float | None = None
    region_scores: dict[str, Any] = field(default_factory=dict)
    indicators: dict[str, Any] = field(default_factory=dict)
    model_status: dict[str, Any] | None = None
    mask_url: str | None = None
    heatmap_url: str | None = None
    message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "method": self.method,
            "label": self.label,
            "confidence": self.confidence,
            "region_scores": self.region_scores,
            "indicators": self.indicators,
            "model_status": self.model_status,
            "mask_url": self.mask_url,
            "heatmap_url": self.heatmap_url,
            "message": self.message,
        }
