"""Optional TensorRT hook — not required for local dev."""
from __future__ import annotations

from pathlib import Path

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("tensorrt")


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401
        return True
    except Exception:
        return False


def load_engine(_path: Path):
    logger.debug("tensorrt_engine_load_not_implemented")
    return None
