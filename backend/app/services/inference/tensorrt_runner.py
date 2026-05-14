"""inference/tensorrt_runner.py — Optional TensorRT wrapper (stub-safe)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def run_trt_if_available(engine_path: Path | None, inputs: dict[str, Any]) -> dict[str, Any] | None:
    """Returns None unless a TensorRT engine is wired in — no synthetic predictions."""
    _ = (engine_path, inputs)
    return None
