"""websocket_manager.py — Connection manager for active WebSocket sessions."""
from __future__ import annotations
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class WebSocketManager:
    """
    Tracks active WebSocket connections keyed by session_id.
    Provides broadcast and targeted send helpers.
    """

    def __init__(self) -> None:
        self._connections: dict[str, WebSocket] = {}

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections[session_id] = websocket
        logger.info("WS connected: session=%s total=%d", session_id, len(self._connections))

    def disconnect(self, session_id: str) -> None:
        self._connections.pop(session_id, None)
        logger.info("WS disconnected: session=%s", session_id)

    async def send_json(self, session_id: str, data: dict[str, Any]) -> bool:
        """Send JSON to a specific session. Returns False if session not found."""
        ws = self._connections.get(session_id)
        if ws is None:
            return False
        try:
            await ws.send_json(data)
            return True
        except Exception as exc:
            logger.warning("WS send failed session=%s: %s", session_id, exc)
            self.disconnect(session_id)
            return False

    async def broadcast(self, data: dict[str, Any]) -> None:
        """Send JSON to all connected sessions."""
        dead: list[str] = []
        for sid, ws in list(self._connections.items()):
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(sid)
        for sid in dead:
            self.disconnect(sid)

    @property
    def active_count(self) -> int:
        return len(self._connections)

    def is_connected(self, session_id: str) -> bool:
        return session_id in self._connections


# Module-level singleton for use across routes
ws_manager = WebSocketManager()
