"""Rule engine plus optional LightGBM routine ranking model."""
from __future__ import annotations

from typing import Any

from backend.app.ai.inference.model_loader import resolve_for_task


class RoutineRanker:
    task_key = "routine_ranker"

    def rank(self, scan_report: dict[str, Any], preferences: dict[str, Any] | None = None) -> dict[str, Any]:
        resolved = resolve_for_task(self.task_key)
        prefs = preferences or {}
        dry = ((scan_report.get("dryness_report") or {}).get("roughness_area_ratio") or 0) > 0.03
        oily = ((scan_report.get("oiliness_report") or {}).get("shine_area_ratio") or 0) > 0.03
        red = ((scan_report.get("redness_report") or {}).get("redness_area_ratio") or 0) > 0.03
        pigmentation = ((scan_report.get("pigmentation_report") or {}).get("affected_area_ratio") or 0) > 0.03
        morning = ["gentle cleanser", "moisturizer", "broad-spectrum sunscreen"]
        night = ["gentle cleanser", "moisturizer"]
        weekly = []
        if oily:
            night.insert(1, "salicylic-acid product if tolerated")
        if dry:
            morning.insert(1, "hydrating serum")
            weekly.append("barrier-support night")
        if pigmentation:
            morning.insert(1, "antioxidant or niacinamide product")
        avoid = ["harsh scrubs", "unverified bleaching products"]
        if red:
            avoid.extend(["fragrance-heavy products", "stacking strong actives"])
        return {
            "status": "rules_ranked",
            "method": "rule_engine_lightgbm_ranking_model",
            "morning_routine": [{"step": item, "explanation": "Selected from visual indicators and preferences."} for item in morning],
            "night_routine": [{"step": item, "explanation": "Selected from visual indicators and preferences."} for item in night],
            "weekly_routine": [{"step": item, "explanation": "Optional support step; patch-test first."} for item in weekly],
            "avoid_list": avoid + list(prefs.get("avoid_ingredients", [])),
            "ingredient_suggestions": ["niacinamide", "ceramides", "glycerin"],
            "sunscreen_guidance": "Use broad-spectrum sunscreen during daytime; reapply with prolonged outdoor exposure.",
            "patch_test_warning": "Patch-test new products and introduce one product at a time.",
            "dermatologist_escalation_rules": ["Consult a dermatologist for pain, bleeding, rapid change, severe irritation, or medical concerns."],
            "model_status": {
                "status": "model_not_available" if resolved.runtime == "none" else "model_configured",
                "model_name": "LightGBM routine ranking model",
                "missing_weight_path": resolved.config.get("weights_path"),
            },
        }
