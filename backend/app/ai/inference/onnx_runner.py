"""ONNX Runtime wrapper — optional CUDA provider."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("onnx")


class ONNXSession:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.session = self._build(model_path)

    @staticmethod
    def _build(model_path: Path):
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime_not_installed")
            return None
        if not model_path.is_file():
            return None
        providers: list[str | tuple[str, dict[str, Any]]] = ["CPUExecutionProvider"]
        try:
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            pass
        try:
            return ort.InferenceSession(str(model_path), providers=providers)
        except Exception as exc:
            logger.warning("onnx_session_failed err=%s", type(exc).__name__)
            return None

    def run(self, output_names: list[str] | None, input_feed: dict[str, Any]) -> list[Any] | None:
        if self.session is None:
            return None
        try:
            return self.session.run(output_names, input_feed)
        except Exception as exc:
            logger.warning("onnx_run_failed err=%s", type(exc).__name__)
            return None
