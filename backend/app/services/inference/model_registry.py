"""inference/model_registry.py — Named model paths (best-effort, no fake availability)."""
from __future__ import annotations

from dataclasses import dataclass

from backend.app.services.inference.model_loader import resolve_model_path


@dataclass(frozen=True)
class ModelRef:
    name: str
    relative_path: str


REGISTRY: tuple[ModelRef, ...] = (
    ModelRef("acne_detector", "acne/best.pt"),
    ModelRef("pigmentation", "pigmentation/best.onnx"),
    ModelRef("wrinkle_detector", "aging/best.pt"),
    ModelRef("segmentation", "segmentation/best.onnx"),
)


def describe_registry() -> dict[str, dict[str, object]]:
    """Return JSON-safe availability map (path exists or not)."""
    out: dict[str, dict[str, object]] = {}
    for ref in REGISTRY:
        p = resolve_model_path(ref.relative_path)
        out[ref.name] = {"available": p is not None, "relative_path": ref.relative_path}
    return out
