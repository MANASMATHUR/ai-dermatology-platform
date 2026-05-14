"""progress_summary.py — Generate AI-estimated skin journey progress summary."""
from __future__ import annotations
from typing import Any


def generate_progress_summary(
    scan_reports: list[dict[str, Any]],
    product_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Generate a progress summary from a list of scan reports (newest last).

    Each scan report should have at minimum:
        - "date": str (ISO date)
        - "indicators": dict with sub-keys like "acne", "redness", "texture", "glow"

    Returns:
        JSON-safe progress summary dict.
    """
    if not scan_reports:
        return {
            "summary": "No scan history available yet.",
            "trend": "unknown",
            "disclaimer": "AI-estimated summary — not a clinical assessment.",
        }

    def _score(report: dict, *keys: str) -> float | None:
        ind = report.get("indicators", {})
        for k in keys:
            sub = ind.get(k, {})
            for sk in ("severity_score", "redness_score", "texture_score", "glow_score", "pigmentation_score"):
                v = sub.get(sk) if isinstance(sub, dict) else None
                if isinstance(v, (int, float)):
                    return float(v)
        return None

    sorted_reports = sorted(scan_reports, key=lambda r: r.get("date") or "")
    first = sorted_reports[0]
    last = sorted_reports[-1]

    # Compare glow scores as overall proxy
    first_glow = _score(first, "glow") or 0.5
    last_glow = _score(last, "glow") or 0.5
    delta = last_glow - first_glow

    if delta > 0.1:
        trend = "improving"
        trend_text = "Skin indicators show an improving trend."
    elif delta < -0.1:
        trend = "worsening"
        trend_text = "Skin indicators show a worsening trend. Consider consulting a dermatologist."
    else:
        trend = "stable"
        trend_text = "Skin indicators appear stable."

    return {
        "scan_count": len(sorted_reports),
        "date_range": {
            "first": first.get("date"),
            "last": last.get("date"),
        },
        "trend": trend,
        "summary": trend_text,
        "glow_delta": round(delta, 3),
        "disclaimer": (
            "AI-estimated progress summary based on visual indicators — not a clinical assessment. "
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
        ),
    }
