"""settings.py — Re-exports settings from config for backwards compatibility."""
from backend.app.core.config import Settings, settings

__all__ = ["Settings", "settings"]
