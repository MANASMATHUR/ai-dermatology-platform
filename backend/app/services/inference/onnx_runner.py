"""inference/onnx_runner.py — Optional ONNXRuntime wrapper (stub-safe)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def run_onnx_if_available(model_path: Path | None, inputs: dict[str, Any]) -> dict[str, Any] | None:
    """
    Reserved for future ONNX inference.

    Returns None when runtime or model is unavailable — never fabricates outputs.
    """
    _ = (model_path, inputs)
    return None
