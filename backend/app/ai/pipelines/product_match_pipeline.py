"""Production product match pipeline: ingredient rules + optional LightGBM scorer."""
from __future__ import annotations

import re
from typing import Any

from backend.app.ai.classifiers.product_match_lightgbm import ProductMatchLightGBM
from backend.app.ai.inference.pipeline_result_types import DISCLAIMER


class ProductMatchPipeline:
    def __init__(self) -> None:
        self.scorer = ProductMatchLightGBM()

    def analyze(
        self,
        *,
        product_url: str | None = None,
        product_name: str | None = None,
        ingredients_text: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ingredients = self._extract_ingredients(ingredients_text)
        if not ingredients:
            return {
                "status": "needs_manual_ingredients",
                "message": "Product ingredients could not be parsed. Provide manual ingredient text.",
                "product_url": product_url,
                "product_name": product_name,
                "disclaimer": DISCLAIMER,
            }
        scored = self.scorer.score(ingredients, context or {})
        reasons = []
        if scored["detected_irritants"]:
            reasons.append("Contains potential irritants/fragrance/alcohol/essential-oil related ingredients.")
        if scored["comedogenic_risk_ingredients"]:
            reasons.append("Contains ingredients with comedogenic-risk flags.")
        if scored["conflicts"]:
            reasons.append("Contains user allergy or avoid-list ingredients.")
        if not reasons:
            reasons.append("No rule-based high-risk ingredient flags were found.")
        return {
            "status": "success",
            "product_url": product_url,
            "product_name": product_name,
            "ingredients": ingredients,
            "normalized_ingredients": [i.lower() for i in ingredients],
            "result": scored,
            "reasons": reasons,
            "safer_alternatives": [],
            "disclaimer": DISCLAIMER,
        }

    @staticmethod
    def _extract_ingredients(text: str | None) -> list[str]:
        if not text:
            return []
        cleaned = re.sub(r"\bingredients?\s*:\s*", "", text, flags=re.I)
        return [part.strip(" .\n\t").lower() for part in re.split(r"[,;\n]", cleaned) if part.strip(" .\n\t")]
