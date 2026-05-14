"""Load ``model_registry.json`` (committed); paths are relative to repo root."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.ai.config.model_paths import registry_json_path
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("registry")


def load_registry() -> dict[str, Any]:
    path = registry_json_path()
    if not path.is_file():
        logger.warning("model_registry_missing path=%s", path.name)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.error("model_registry_invalid err=%s", type(exc).__name__)
        return {}


def get_task_config(task_key: str) -> dict[str, Any]:
    reg = load_registry()
    entry = reg.get(task_key)
    return entry if isinstance(entry, dict) else {}
