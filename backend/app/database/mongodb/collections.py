"""collections.py — MongoDB collection name constants and accessor helpers."""
from __future__ import annotations
from motor.motor_asyncio import AsyncIOMotorCollection

from backend.app.db.mongodb import get_db

# Collection name constants
USERS = "users"
SKIN_PROFILES = "skin_profiles"
HEALTH_HISTORY = "health_history"
SCAN_REPORTS = "scan_reports"
SCAN_HISTORY = "scan_history"
PRODUCTS = "products"
REVIEWS = "reviews"
INVENTORY = "inventory"
ROUTINES = "routines"
PROGRESS = "progress"
CHAT_MEMORY = "chat_memory"
ENVIRONMENT_LOGS = "environment_logs"
HEALTH_RECORDS = "health_records"
SKIN_HISTORY = "skin_history"
RECOMMENDATIONS = "recommendation_history"


def get_collection(name: str) -> AsyncIOMotorCollection:
    return get_db()[name]
