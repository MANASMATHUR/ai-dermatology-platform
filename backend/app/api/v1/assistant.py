"""Assistant API."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.app.services.assistant.skincare_assistant import answer

router = APIRouter(prefix="/api/v1/assistant", tags=["assistant"])


class ConversationMessage(BaseModel):
    role: str
    content: str


class AssistantChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    skin_profile: dict[str, Any] = Field(default_factory=dict)
    latest_scan: dict[str, Any] = Field(default_factory=dict)
    latest_scan_id: str | None = None
    shelf_items: list[Any] = Field(default_factory=list)
    routine_items: list[Any] = Field(default_factory=list)
    product_context: dict[str, Any] = Field(default_factory=dict)
    conversation: list[ConversationMessage] = Field(default_factory=list)


@router.post("/chat")
async def assistant_chat(payload: AssistantChatRequest) -> dict[str, Any]:
    return answer(payload.model_dump())

