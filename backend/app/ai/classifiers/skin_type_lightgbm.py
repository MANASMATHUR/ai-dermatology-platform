"""LightGBM skin type model wrapper with heuristic fallback."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.ai.config.model_paths import repo_root
from backend.app.ai.inference.model_loader import resolve_for_task


class SkinTypeLightGBM:
    task_key = "skin_type_classification"

    def __init__(self) -> None:
        self._loaded = False
        self._model = None
        self._metadata: dict[str, Any] = {}

    def _load(self):
        if self._loaded:
            return self._model
        self._resolved = resolve_for_task(self.task_key)
        resolved = self._resolved
        if resolved.runtime == "lightgbm" and resolved.path is not None:
            try:
                import lightgbm as lgb

                self._model = lgb.Booster(model_file=str(resolved.path))
                metadata_path = resolved.config.get("metadata_path")
                if metadata_path:
                    path = Path(metadata_path)
                    if not path.is_absolute():
                        path = repo_root() / path
                    if path.is_file():
                        self._metadata = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self._model = None
        self._loaded = True
        return self._model

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        model = self._load()
        resolved = getattr(self, "_resolved", resolve_for_task(self.task_key))
        if model is not None:
            feature_names = self._metadata.get("feature_names") or []
            classes = self._metadata.get("classes") or resolved.config.get("classes") or []
            if feature_names and classes:
                row = np.asarray([[float(features.get(name, 0.0) or 0.0) for name in feature_names]], dtype=np.float32)
                proba = model.predict(row)
                class_index = int(np.argmax(proba[0]))
                confidence = float(proba[0][class_index])
                return {
                    "status": "success",
                    "method": "lightgbm_fusion_model",
                    "label": "AI-estimated cosmetic skin type indicators",
                    "skin_type_estimate": str(classes[class_index]),
                    "confidence": confidence,
                    "model_status": {
                        "status": "model_loaded",
                        "model_name": "LightGBM skin type classifier",
                    },
                    "features_used": {name: float(features.get(name, 0.0) or 0.0) for name in feature_names},
                }

        shine = float(features.get("shine_area_ratio") or 0.0)
        rough = float(features.get("roughness_area_ratio") or 0.0)
        red = float(features.get("redness_area_ratio") or 0.0)
        if shine > 0.035 and rough > 0.025:
            estimate = "combination"
        elif shine > 0.035:
            estimate = "oily"
        elif rough > 0.035:
            estimate = "dry"
        elif red > 0.04:
            estimate = "sensitive-leaning"
        else:
            estimate = "balanced"
        return {
            "status": "heuristic_fusion_estimate" if resolved.runtime == "none" else "model_configured_heuristic_fallback",
            "method": "lightgbm_fusion_model",
            "label": "AI-estimated cosmetic skin type indicators",
            "skin_type_estimate": estimate,
            "confidence": None if resolved.runtime == "none" else 0.0,
            "model_status": {
                "status": "model_not_available" if resolved.runtime == "none" else "model_configured",
                "model_name": "LightGBM skin type classifier",
                "missing_weight_path": resolved.config.get("weights_path"),
            },
            "features_used": features,
        }
