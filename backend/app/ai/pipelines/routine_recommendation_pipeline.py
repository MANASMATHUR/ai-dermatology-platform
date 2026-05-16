"""Routine recommendation pipeline."""
from __future__ import annotations

from typing import Any

from backend.app.ai.classifiers.routine_ranker import RoutineRanker
from backend.app.ai.inference.pipeline_result_types import DISCLAIMER


class RoutineRecommendationPipeline:
    def __init__(self) -> None:
        self.ranker = RoutineRanker()

    def recommend(self, scan_report: dict[str, Any], preferences: dict[str, Any] | None = None) -> dict[str, Any]:
        out = self.ranker.rank(scan_report, preferences)
        out["disclaimer"] = DISCLAIMER
        return out
