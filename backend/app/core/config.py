from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "AI Dermatology Platform"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "skin_ai"

    REDIS_URL: str = "redis://localhost:6379"

    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""

    MODEL_DIR: str = "models/"
    UPLOAD_DIR: str = "uploads/"

    SECRET_KEY: str = "change-me-in-production"


settings = Settings()
