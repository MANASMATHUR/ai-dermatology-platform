"""home_remedy_tracker.py — Track home remedies and flag potentially harmful ones."""
from __future__ import annotations
from typing import Any

# Remedies known to be potentially harmful
_HARMFUL_REMEDIES: dict[str, str] = {
    "lemon juice": "High acidity can cause chemical burns and photosensitivity.",
    "baking soda": "Disrupts skin pH; can damage the skin barrier.",
    "toothpaste": "Contains irritants not formulated for facial skin.",
    "hydrogen peroxide": "Can damage healthy skin cells and delay healing.",
    "apple cider vinegar": "Undiluted use can cause chemical burns.",
    "steroid cream": "Unsupervised use can cause skin thinning and rebound flares.",
    "fairness cream": "Many contain harmful bleaching agents; avoid unsupervised use.",
    "coconut oil": "Highly comedogenic; may worsen acne-prone skin.",
}

# Remedies generally considered safe
_SAFE_REMEDIES: set[str] = {
    "aloe vera", "oatmeal mask", "honey mask", "green tea compress",
    "cold compress", "rose water", "cucumber slices",
}


def track_remedy(
    remedy_name: str,
    outcome: str | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    """
    Record a home remedy entry and flag if potentially harmful.
    """
    name_lower = remedy_name.lower().strip()
    harmful_reason = None
    for key, reason in _HARMFUL_REMEDIES.items():
        if key in name_lower:
            harmful_reason = reason
            break

    is_safe = any(s in name_lower for s in _SAFE_REMEDIES)

    return {
        "remedy": remedy_name,
        "outcome": outcome,
        "date": date,
        "potentially_harmful": harmful_reason is not None,
        "harmful_reason": harmful_reason,
        "generally_safe": is_safe,
        "disclaimer": "AI-estimated safety flag — consult a dermatologist before using home remedies.",
    }


def summarize_remedies(remedy_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a list of remedy records."""
    harmful = [r for r in remedy_records if r.get("potentially_harmful")]
    return {
        "total": len(remedy_records),
        "harmful_count": len(harmful),
        "harmful_remedies": [r["remedy"] for r in harmful],
        "escalate": len(harmful) > 0,
        "disclaimer": "AI-estimated summary — not a clinical assessment.",
    }
