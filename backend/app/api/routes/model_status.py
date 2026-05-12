"""model_status.py — /api/v1/models/status endpoint."""
from __future__ import annotations
import logging
from pathlib import Path

from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.api.schemas.analysis_schema import ModelInfo, ModelStatusResponse

logger = logging.getLogger("api.model_status")
router = APIRouter(prefix="/api/v1/models", tags=["model-status"])

# Expected model files relative to MODEL_DIR
_EXPECTED_MODELS: list[dict] = [
    {"name": "acne_detector",       "file": "acne/best.pt",           "note": "YOLOv8 acne detection"},
    {"name": "segmentation",        "file": "segmentation/best.onnx", "note": "Skin segmentation (UNet/DeepLabV3)"},
    {"name": "pigmentation",        "file": "pigmentation/best.onnx", "note": "Pigmentation classifier"},
    {"name": "wrinkle_detector",    "file": "aging/best.pt",          "note": "YOLOv8 wrinkle detection"},
    {"name": "face_mesh",           "file": None,                     "note": "MediaPipe FaceMesh (runtime package)"},
    {"name": "face_detection",      "file": None,                     "note": "MediaPipe Face Detection (runtime package)"},
]


def _check_mediapipe() -> str:
    try:
        import mediapipe  # noqa: F401
        return "loaded"
    except ImportError:
        return "not_loaded"


@router.get(
    "/status",
    response_model=ModelStatusResponse,
    summary="Check which AI models are available",
)
async def model_status():
    """
    Returns availability status for each expected model file.
    Missing models fall back to lightweight visual proxies — no fake predictions.
    """
    model_dir = Path(settings.MODEL_DIR)
    mp_status = _check_mediapipe()

    models: list[ModelInfo] = []
    loaded_count = 0

    for spec in _EXPECTED_MODELS:
        name = spec["name"]
        file_rel = spec["file"]
        note = spec.get("note", "")

        if file_rel is None:
            # Runtime package (MediaPipe)
            s = mp_status
            models.append(ModelInfo(name=name, status=s, path=None, note=note))
            if s == "loaded":
                loaded_count += 1
            continue

        model_path = model_dir / file_rel
        if model_path.exists():
            models.append(ModelInfo(name=name, status="loaded", path=str(model_path), note=note))
            loaded_count += 1
        else:
            models.append(ModelInfo(
                name=name,
                status="not_loaded",
                path=str(model_path),
                note=f"{note} — place file at {model_path} to enable full inference",
            ))

    total = len(models)
    if loaded_count == total:
        overall = "all_loaded"
    elif loaded_count == 0:
        overall = "none_loaded"
    else:
        overall = "partial"

    return ModelStatusResponse(status=overall, models=models)
