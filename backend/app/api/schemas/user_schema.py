from __future__ import annotations
from datetime import datetime
from pydantic import BaseModel, EmailStr


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    role: str = "user"
    created_at: datetime | None = None


class UserUpdate(BaseModel):
    full_name: str | None = None
    email: EmailStr | None = None
