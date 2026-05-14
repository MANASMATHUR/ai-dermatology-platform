"""trend_forecasting.py — Simple linear trend extrapolation for skin scores."""
from __future__ import annotations
from typing import Any


def forecast_trend(
    data_points: list[dict[str, Any]],
    steps_ahead: int = 1,
) -> dict[str, Any]:
    """
    Extrapolate the next value(s) using simple linear regression on data_points.

    Args:
        data_points: List of {"date": str, "value": float | None} dicts.
        steps_ahead: How many steps to forecast.

    Returns:
        JSON-safe forecast dict. Marked as low-confidence estimate.
    """
    values = [p["value"] for p in data_points if p.get("value") is not None]

    if len(values) < 2:
        return {
            "forecast": None,
            "confidence": "low",
            "note": "Insufficient data for forecasting.",
            "disclaimer": "AI-estimated forecast — not a clinical prediction.",
        }

    n = len(values)
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    slope = num / den if den != 0 else 0.0
    intercept = y_mean - slope * x_mean

    forecasts = [round(intercept + slope * (n - 1 + i + 1), 4) for i in range(steps_ahead)]
    forecasts = [max(0.0, min(1.0, f)) for f in forecasts]

    return {
        "forecast": forecasts[0] if steps_ahead == 1 else forecasts,
        "slope": round(slope, 4),
        "confidence": "low",
        "note": "Linear extrapolation only — actual results depend on many factors.",
        "disclaimer": "AI-estimated forecast — not a clinical prediction.",
    }
