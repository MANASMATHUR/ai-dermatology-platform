"""feature_flags.py — Simple environment-driven feature flags."""
from __future__ import annotations
import os


_FLAGS: dict[str, bool] = {
    "skin_analysis": True,
    "haircare_analysis": True,
    "product_intelligence": True,
    "ai_chat": True,
    "payments": True,
    "teleconsultation": True,
    "realtime_scan": True,
    "environment_ai": True,
    "diet_ai": True,
    "glowup": True,
}


def is_enabled(flag: str) -> bool:
    """Check if a feature flag is enabled. Env var FEATURE_<FLAG_UPPER>=false disables it."""
    env_key = f"FEATURE_{flag.upper()}"
    env_val = os.getenv(env_key)
    if env_val is not None:
        return env_val.lower() not in ("false", "0", "off", "no")
    return _FLAGS.get(flag, False)


def get_all_flags() -> dict[str, bool]:
    return {flag: is_enabled(flag) for flag in _FLAGS}
