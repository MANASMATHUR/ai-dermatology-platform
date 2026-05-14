"""Structured errors for AI flows."""


class AIUserError(Exception):
    """User-fixable configuration or dataset issues."""


class AIModelMissingError(Exception):
    """Weights or ONNX not present — expected in dev."""
