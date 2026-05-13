"""ai_review_ready_report.py — Assemble the final JSON-safe report for API response."""
from __future__ import annotations
import time
import uuid
from typing import Any

from .skin_condition_summary import generate_summary
from .dermatologist_escalation import check_escalation


def build_report(
    merged: dict[str, Any],
    request_id: str | None = None,
    processing_ms: float | None = None,
    recommendations: list[str] | None = None,
) -> dict[str, Any]:
    """
    Assemble the final AI review-ready report from merged indicators.

    Adds:
    - Plain-language summary
    - Dermatologist escalation decision
    - Recommendations list
    - Standard disclaimers
    - Request metadata

    Args:
        merged: Output of visual_indicator_merger.merge_indicators().
        request_id: Optional request identifier.
        processing_ms: Total pipeline processing time.
        recommendations: Optional list of recommendation strings.

    Returns:
        JSON-safe final report dict matching the Phase 6 output contract.
    """
    summary = generate_summary(merged)
    escalation_indicators = merged.pop("_escalation_indicators", merged.get("indicators", {}))
    escalation = check_escalation(escalation_indicators)

    report: dict[str, Any] = {
        "analysis_type": merged.get("analysis_type", "AI-estimated visual indicators"),
        "medical_disclaimer": "Not a medical diagnosis.",
        "confidence": merged.get("confidence", 0.0),
        "quality": merged.get("quality", {}),
        "face": merged.get("face", {}),
        "skin_tone": merged.get("skin_tone", {}),
        "regions": merged.get("regions", {}),
        "indicators": merged.get("indicators", {}),
        "heatmaps": merged.get("heatmaps", {}),
        "summary": summary,
        "recommendations": recommendations or [],
        "dermatologist_escalation": {
            "needed": escalation["needed"],
            "reason": escalation.get("reason"),
            "message": escalation.get("message"),
        },
        "request_id": request_id or str(uuid.uuid4())[:12],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "processing_ms": processing_ms,
        "limitations": (
            "This analysis is based on visual image proxies only. "
            "Accuracy depends on image quality, lighting, and skin tone. "
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
        ),
    }

    return report
