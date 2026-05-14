"""Shared training helpers."""
from __future__ import annotations

from pathlib import Path

import yaml

from backend.app.ai.config.model_paths import repo_root


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def checkpoints_dir(task: str) -> Path:
    p = repo_root() / "datasets" / "processed" / task / "checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p
