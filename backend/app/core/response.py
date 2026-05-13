"""response.py — Common API response helpers matching the design contract."""
from __future__ import annotations
from typing import Any


def success(data: Any = None, message: str = "OK", meta: dict | None = None) -> dict:
    return {
        "success": True,
        "message": message,
        "data": data,
        "meta": meta or {},
    }


def error(code: str, message: str, details: dict | None = None, meta: dict | None = None) -> dict:
    return {
        "success": False,
        "error": {"code": code, "message": message, "details": details or {}},
        "meta": meta or {},
    }


def paginated(items: list, total: int, page: int, page_size: int, meta: dict | None = None) -> dict:
    return {
        "success": True,
        "message": "OK",
        "data": items,
        "meta": {
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": max(1, (total + page_size - 1) // page_size),
            **(meta or {}),
        },
    }
