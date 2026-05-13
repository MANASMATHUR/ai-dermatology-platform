"""exceptions.py — Domain-specific exception hierarchy."""
from __future__ import annotations


class AppError(Exception):
    """Base application error."""
    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str = "An unexpected error occurred", details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    error_code = "NOT_FOUND"

    def __init__(self, resource: str = "Resource", details: dict | None = None):
        super().__init__(f"{resource} not found", details)


class ValidationError(AppError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class AuthenticationError(AppError):
    status_code = 401
    error_code = "AUTHENTICATION_ERROR"

    def __init__(self, message: str = "Authentication required", details: dict | None = None):
        super().__init__(message, details)


class AuthorizationError(AppError):
    status_code = 403
    error_code = "AUTHORIZATION_ERROR"

    def __init__(self, message: str = "Permission denied", details: dict | None = None):
        super().__init__(message, details)


class ConflictError(AppError):
    status_code = 409
    error_code = "CONFLICT"


class RateLimitError(AppError):
    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"

    def __init__(self, message: str = "Too many requests", details: dict | None = None):
        super().__init__(message, details)


class ServiceUnavailableError(AppError):
    status_code = 503
    error_code = "SERVICE_UNAVAILABLE"


class ConfigurationError(AppError):
    """Raised when a required external service or model is not configured."""
    status_code = 503
    error_code = "CONFIGURATION_ERROR"


class AIModelError(AppError):
    """Raised when an AI model is missing or fails. Never produces fake outputs."""
    status_code = 503
    error_code = "AI_MODEL_UNAVAILABLE"
