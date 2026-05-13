from __future__ import annotations
from pydantic import BaseModel


class ProfileUpdate(BaseModel):
    full_name: str | None = None
    phone: str | None = None
    date_of_birth: str | None = None
    gender: str | None = None
    location: str | None = None
    avatar_url: str | None = None


class ProfileOut(ProfileUpdate):
    user_id: str
