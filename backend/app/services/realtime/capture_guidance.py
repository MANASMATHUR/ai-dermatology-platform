"""capture_guidance.py — Multi-angle guided capture state machine."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

CAPTURE_ANGLES = ["front", "left", "right", "forehead", "chin", "left_cheek", "right_cheek"]

# Yaw/pitch thresholds for each angle (degrees)
_ANGLE_CRITERIA: dict[str, dict[str, tuple[float, float]]] = {
    "front":       {"yaw": (-20, 20),  "pitch": (-20, 20)},
    "left":        {"yaw": (25, 60),   "pitch": (-20, 20)},
    "right":       {"yaw": (-60, -25), "pitch": (-20, 20)},
    "forehead":    {"yaw": (-20, 20),  "pitch": (-50, -20)},
    "chin":        {"yaw": (-20, 20),  "pitch": (20, 50)},
    "left_cheek":  {"yaw": (15, 45),   "pitch": (-15, 15)},
    "right_cheek": {"yaw": (-45, -15), "pitch": (-15, 15)},
}

_GUIDANCE_MESSAGES: dict[str, str] = {
    "front":       "Look straight at the camera",
    "left":        "Turn your head to the left",
    "right":       "Turn your head to the right",
    "forehead":    "Tilt your head down slightly to show your forehead",
    "chin":        "Tilt your head up slightly to show your chin and jaw",
    "left_cheek":  "Turn slightly left to show your left cheek",
    "right_cheek": "Turn slightly right to show your right cheek",
}


@dataclass
class CaptureSession:
    required_angles: list[str] = field(default_factory=lambda: list(CAPTURE_ANGLES))
    captured: dict[str, bool] = field(default_factory=dict)
    current_angle_idx: int = 0

    def __post_init__(self) -> None:
        self.captured = {a: False for a in self.required_angles}

    @property
    def current_angle(self) -> str | None:
        if self.current_angle_idx < len(self.required_angles):
            return self.required_angles[self.current_angle_idx]
        return None

    @property
    def complete(self) -> bool:
        return all(self.captured.values())

    def mark_captured(self, angle: str) -> None:
        if angle in self.captured:
            self.captured[angle] = True
            if self.current_angle == angle:
                self.current_angle_idx += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_angle": self.current_angle,
            "guidance": _GUIDANCE_MESSAGES.get(self.current_angle or "", ""),
            "captured": dict(self.captured),
            "complete": self.complete,
            "progress": f"{sum(self.captured.values())}/{len(self.required_angles)}",
        }


def check_angle_match(
    yaw: float | None,
    pitch: float | None,
    target_angle: str,
) -> bool:
    """Return True if head pose matches the target capture angle."""
    if yaw is None or pitch is None:
        return False
    criteria = _ANGLE_CRITERIA.get(target_angle)
    if not criteria:
        return False
    yaw_ok = criteria["yaw"][0] <= yaw <= criteria["yaw"][1]
    pitch_ok = criteria["pitch"][0] <= pitch <= criteria["pitch"][1]
    return yaw_ok and pitch_ok


def get_pose_guidance(yaw: float | None, pitch: float | None, target_angle: str) -> list[str]:
    """Return actionable guidance strings to reach the target angle."""
    if yaw is None or pitch is None:
        return ["look_straight"]
    guidance: list[str] = []
    criteria = _ANGLE_CRITERIA.get(target_angle, {})
    if "yaw" in criteria:
        ymin, ymax = criteria["yaw"]
        if yaw < ymin:
            guidance.append("turn_left")
        elif yaw > ymax:
            guidance.append("turn_right")
    if "pitch" in criteria:
        pmin, pmax = criteria["pitch"]
        if pitch < pmin:
            guidance.append("tilt_up")
        elif pitch > pmax:
            guidance.append("tilt_down")
    return guidance or ["hold_still"]
