"""Resolve repository root and model/dataset paths."""
from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Project root (parent of ``backend/``)."""
    # backend/app/ai/config/model_paths.py → parents[4] == repo root
    return Path(__file__).resolve().parents[4]


def models_dir() -> Path:
    return repo_root() / "models"


def datasets_dir() -> Path:
    return repo_root() / "datasets"


def registry_json_path() -> Path:
    return models_dir() / "registry" / "model_registry.json"


def generated_scans_dir(scan_id: str) -> Path:
    p = repo_root() / "backend" / "storage" / "generated" / "scans" / scan_id
    p.mkdir(parents=True, exist_ok=True)
    return p
