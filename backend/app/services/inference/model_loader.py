"""inference/model_loader.py — Optional ONNX/TensorRT weight discovery (no fake claims)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger(__name__)


def resolve_model_path(relative: str) -> Path | None:
    """Return path if file exists under ``MODEL_DIR``; otherwise None. Blocks path traversal."""
    rel = Path(relative)
    if rel.is_absolute() or any(p == ".." for p in rel.parts):
        logger.warning("model path traversal blocked")
        return None
    base = Path(settings.MODEL_DIR).expanduser().resolve()
    try:
        p = (base / rel).resolve()
        p.relative_to(base)
    except ValueError:
        logger.warning("model path outside MODEL_DIR blocked")
        return None
    if p.is_file():
        return p
    logger.debug("model file missing under MODEL_DIR")
    return None


def try_load_optional_model(relative_path: str) -> Any:
    """
    Reserved hook for future ONNX/TensorRT sessions.

    Returns None today — callers must treat as *no deep model* and use classical fallback.
    """
    _ = relative_path
    return None
