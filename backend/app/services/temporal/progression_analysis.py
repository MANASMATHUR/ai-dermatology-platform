"""progression_analysis.py — Analyze score progression across scan reports."""
from __future__ import annotations
from typing import Any


def analyze_progression(
    scan_reports: list[dict[str, Any]],
    score_key: str = "glow_score",
) -> dict[str, Any]:
    """
    Extract a named score across sorted scan reports and compute trend.

    Args:
        scan_reports: List of scan report dicts with "date" and "indicators".
        score_key: Which score to track (e.g. "glow_score", "redness_score").

    Returns:
        JSON-safe progression dict with data points and trend direction.
    """
    if not scan_reports:
        return {"data_points": [], "trend": "unknown", "score_key": score_key}

    sorted_reports = sorted(scan_reports, key=lambda r: r.get("date") or "")
    data_points: list[dict[str, Any]] = []

    for r in sorted_reports:
        ind = r.get("indicators", {})
        # Search nested indicator dicts for the score key
        value = None
        for sub in ind.values():
            if isinstance(sub, dict) and score_key in sub:
                v = sub[score_key]
                if isinstance(v, (int, float)):
                    value = float(v)
                    break
        data_points.append({"date": r.get("date"), "value": value})

    values = [p["value"] for p in data_points if p["value"] is not None]
    if len(values) >= 2:
        delta = values[-1] - values[0]
        trend = "improving" if delta > 0.05 else ("worsening" if delta < -0.05 else "stable")
    else:
        trend = "insufficient_data"

    return {
        "score_key": score_key,
        "data_points": data_points,
        "trend": trend,
        "disclaimer": "AI-estimated progression — not a clinical assessment.",
    }
