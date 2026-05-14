"""AI-specific settings (subset; extends core app settings where needed)."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AI_", extra="ignore")

    MIN_SHORT_SIDE: int = Field(default=80, ge=32)
    MAX_IMAGE_SIDE: int = Field(default=4096, ge=256)
    FACE_REQUIRED_SHORT_SIDE: int = Field(default=200, ge=0)
    CLAHE_CLIP: float = Field(default=2.0, ge=0.1, le=8.0)
    TRAIN_VAL_RATIO: float = Field(default=0.15, ge=0.05, le=0.45)
    TRAIN_TEST_RATIO: float = Field(default=0.15, ge=0.05, le=0.45)
    SPLIT_SEED: int = Field(default=42)


@lru_cache
def get_ai_settings() -> AISettings:
    return AISettings()
