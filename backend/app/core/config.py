"""config.py — Application settings via pydantic-settings."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    APP_NAME: str = "AI Dermatology Platform"
    ENVIRONMENT: str = Field(default="development")
    DEBUG: bool = False

    # Database
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "skin_ai"
    REDIS_URL: str = "redis://localhost:6379"
    POSTGRES_URL: str = ""

    # Storage
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""
    CLOUDINARY_URL: str = ""
    S3_BUCKET: str = ""
    S3_REGION: str = ""
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""

    # Auth / JWT
    SECRET_KEY: str = "change-me-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 30

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Storage paths
    MODEL_DIR: str = "models/"
    UPLOAD_DIR: str = "backend/storage/uploads"

    # Product intelligence search provider.
    # Supported providers: "", "brave", "serpapi", "serper", "tavily". Empty disables online search.
    SEARCH_API_PROVIDER: str = ""
    SEARCH_API_KEY: str = ""
    SEARCH_MAX_RESULTS: int = Field(default=5, ge=1, le=10)

    # Assistant provider. Empty uses deterministic rule-based fallback.
    ASSISTANT_PROVIDER: str = ""
    ASSISTANT_API_KEY: str = ""
    ASSISTANT_MODEL: str = ""

    # Skin analysis upload (POST /api/v1/analyze/skin)
    SKIN_ANALYSIS_MAX_UPLOAD_BYTES: int = Field(default=10 * 1024 * 1024, ge=1)
    SKIN_ANALYSIS_MAX_IMAGE_PIXELS: int = Field(
        default=36_000_000,
        ge=1,
        description="Reject decoded images larger than width*height (e.g. decompression bomb / huge frames).",
    )
    SKIN_ANALYSIS_SCAN_MAX_PER_WINDOW: int = Field(default=20, ge=1)
    SKIN_ANALYSIS_SCAN_WINDOW_SECONDS: int = Field(default=60, ge=1)
    SKIN_ANALYSIS_LARGE_UPLOAD_MIN_BYTES: int = Field(
        default=5 * 1024 * 1024,
        ge=1,
        description="Uploads at or above this size count toward abuse throttling.",
    )
    SKIN_ANALYSIS_ABUSE_WINDOW_SECONDS: int = Field(default=3600, ge=60)
    SKIN_ANALYSIS_MAX_LARGE_UPLOADS_PER_WINDOW: int = Field(default=40, ge=1)
    STORAGE_USE_SIGNED_URLS: bool = Field(
        default=False,
        description="If True, Supabase responses use time-limited signed URLs instead of public URLs.",
    )
    STORAGE_SIGNED_URL_EXPIRES_SECONDS: int = Field(default=3600, ge=60, le=86400)
    SKIN_ANALYSIS_MIN_BLUR_DISPLAY: int = Field(
        default=12,
        ge=0,
        le=100,
        description="HTTP 422 when decoded face image blur display score is below this.",
    )
    SKIN_ANALYSIS_MIN_LIGHTING_DISPLAY: int = Field(
        default=20,
        ge=0,
        le=100,
        description="HTTP 422 when lighting display score is below this.",
    )

    @field_validator("ENVIRONMENT")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        allowed = {"development", "staging", "production", "test"}
        normalized = value.lower().strip()
        if normalized not in allowed:
            raise ValueError(f"ENVIRONMENT must be one of: {sorted(allowed)}")
        return normalized

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            if not value.strip():
                return []
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("SEARCH_MAX_RESULTS", mode="before")
    @classmethod
    def clamp_search_max_results(cls, value: int | str) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 5
        return max(1, min(parsed, 10))

    @model_validator(mode="after")
    def validate_production_secrets(self) -> "Settings":
        if self.is_production:
            if self.SECRET_KEY == "change-me-in-production":
                raise ValueError("SECRET_KEY must be set securely in production.")
            if "*" in self.CORS_ORIGINS:
                raise ValueError("CORS_ORIGINS cannot contain '*' in production.")
        return self

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def is_test(self) -> bool:
        return self.ENVIRONMENT == "test"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
