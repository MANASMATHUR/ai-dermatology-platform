"""routine_adherence_timeline.py — Track routine adherence over time."""
from __future__ import annotations
from typing import Any


def build_adherence_timeline(
    adherence_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build an adherence timeline from daily/weekly log entries.

    Each log entry should have:
        - "date": str
        - "completed": bool (whether routine was completed)
        - "steps_done": list[str] (optional)

    Returns:
        JSON-safe adherence summary with streak and completion rate.
    """
    if not adherence_logs:
        return {"completion_rate": None, "streak": 0, "timeline": []}

    sorted_logs = sorted(adherence_logs, key=lambda log: log.get("date") or "")
    completed = [log for log in sorted_logs if log.get("completed", False)]
    rate = round(len(completed) / len(sorted_logs), 3)

    # Current streak (consecutive completed from end)
    streak = 0
    for log in reversed(sorted_logs):
        if log.get("completed", False):
            streak += 1
        else:
            break

    return {
        "total_days": len(sorted_logs),
        "completed_days": len(completed),
        "completion_rate": rate,
        "current_streak": streak,
        "timeline": sorted_logs,
        "disclaimer": "AI-estimated adherence summary based on user-reported data.",
    }
