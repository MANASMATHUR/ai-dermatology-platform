"""Resolve model files; runtime priority TRT → ONNX → PyTorch → none."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from backend.app.ai.config.model_paths import repo_root
from backend.app.ai.inference.model_registry import get_task_config
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("model_loader")

RuntimeKind = Literal["tensorrt", "onnx", "pytorch", "lightgbm", "none"]


@dataclass
class ResolvedModel:
    task_key: str
    runtime: RuntimeKind
    path: Path | None
    framework: str
    config: dict[str, Any]


def _resolve(p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = repo_root() / path
    path = path.resolve()
    try:
        path.relative_to(repo_root().resolve())
    except ValueError:
        logger.warning("model_path_outside_repo_blocked")
        return None
    return path if path.is_file() else None


def resolve_for_task(task_key: str) -> ResolvedModel:
    cfg = get_task_config(task_key)
    fw = str(cfg.get("framework", ""))
    trt = _resolve(cfg.get("tensorrt_path"))
    if trt is not None:
        return ResolvedModel(task_key, "tensorrt", trt, fw, cfg)
    onnx_p = _resolve(cfg.get("onnx_path"))
    if onnx_p is not None:
        return ResolvedModel(task_key, "onnx", onnx_p, fw, cfg)
    pt = _resolve(cfg.get("weights_path"))
    if pt is not None:
        if str(cfg.get("framework", "")).lower() == "lightgbm" or pt.suffix.lower() in {".txt", ".lgb", ".lgbm"}:
            return ResolvedModel(task_key, "lightgbm", pt, fw, cfg)
        return ResolvedModel(task_key, "pytorch", pt, fw, cfg)
    return ResolvedModel(task_key, "none", None, fw, cfg)


def try_load_yolo(resolved: ResolvedModel):
    if resolved.runtime != "pytorch" or resolved.path is None:
        return None
    suf = resolved.path.suffix.lower()
    if suf not in (".pt", ".pth"):
        return None
    try:
        from ultralytics import YOLO

        return YOLO(str(resolved.path))
    except Exception as exc:
        logger.warning("yolo_load_failed task=%s err=%s", resolved.task_key, type(exc).__name__)
        return None


def pick_device():
    try:
        import torch

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        return "cpu"
