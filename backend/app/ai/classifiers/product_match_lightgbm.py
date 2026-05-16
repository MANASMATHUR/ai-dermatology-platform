"""Ingredient rules plus optional LightGBM product compatibility scorer."""
from __future__ import annotations

from typing import Any

from backend.app.ai.inference.model_loader import resolve_for_task

IRRITANTS = {"fragrance", "parfum", "denatured alcohol", "alcohol denat", "peppermint oil", "lemon oil"}
ACNE_RISK = {"isopropyl myristate", "coconut oil", "myristyl myristate", "laureth-4"}
ACTIVES = {"niacinamide", "salicylic acid", "azelaic acid", "retinol", "retinal", "vitamin c", "glycolic acid", "ceramide"}


class ProductMatchLightGBM:
    task_key = "product_compatibility"

    def score(self, ingredients: list[str], context: dict[str, Any]) -> dict[str, Any]:
        resolved = resolve_for_task(self.task_key)
        normalized = [i.strip().lower() for i in ingredients if i and i.strip()]
        irritants = sorted({i for i in normalized if i in IRRITANTS})
        acne_risk = sorted({i for i in normalized if i in ACNE_RISK})
        actives = sorted({i for i in normalized if i in ACTIVES})
        avoid = {str(i).strip().lower() for i in context.get("avoid_ingredients", [])}
        allergies = {str(i).strip().lower() for i in context.get("allergies", [])}
        conflicts = sorted((avoid | allergies) & set(normalized))
        score = 82 - len(irritants) * 12 - len(acne_risk) * 10 - len(conflicts) * 25 + min(8, len(actives) * 2)
        score = max(0, min(100, score))
        decision = "avoid" if conflicts or score < 45 else "caution" if irritants or acne_risk or score < 70 else "use"
        return {
            "status": "rules_scored",
            "method": "ingredient_rules_lightgbm_compatibility_scorer",
            "compatibility_score": score,
            "decision": decision,
            "detected_actives": actives,
            "detected_irritants": irritants,
            "comedogenic_risk_ingredients": acne_risk,
            "conflicts": conflicts,
            "model_status": {
                "status": "model_not_available" if resolved.runtime == "none" else "model_configured",
                "model_name": "LightGBM product compatibility scorer",
                "missing_weight_path": resolved.config.get("weights_path"),
            },
        }
