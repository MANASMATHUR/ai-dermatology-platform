"""realtime_scan.py — FastAPI WebSocket endpoint for real-time face scanning."""
from __future__ import annotations
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/scan", tags=["realtime-scan"])


@router.websocket("/ws")
async def realtime_scan_ws(
    websocket: WebSocket,
    session_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
):
    """
    WebSocket endpoint for real-time face scanning.

    Client sends frames as:
      - JSON: {"frame": "<base64>", "format": "base64"}
      - Binary: raw JPEG/PNG bytes

    Server responds with JSON frame analysis per frame.

    Protocol:
      1. Connect → server sends session_created message.
      2. Client sends frames continuously.
      3. Server responds with per-frame analysis JSON.
      4. Client sends {"action": "close"} to end session.
    """
    await websocket.accept()

    from backend.app.services.realtime.scan_session_manager import (
        create_session, get_session, update_session, close_session
    )
    from backend.app.services.realtime.frame_processor import decode_frame, process_frame
    from backend.app.services.realtime.capture_guidance import (
        CaptureSession, check_angle_match, get_pose_guidance, CAPTURE_ANGLES
    )

    # Create or resume session
    if session_id:
        session = get_session(session_id)
        if session is None:
            await websocket.send_json({"error": "session_not_found", "session_id": session_id})
            await websocket.close()
            return
    else:
        session = create_session(user_id=user_id)
        session_id = session["session_id"]

    capture_session = CaptureSession()
    frame_cache: dict[str, Any] = {}
    frame_index = session.get("frames_processed", 0)

    await websocket.send_json({
        "event": "session_created",
        "session_id": session_id,
        "capture": capture_session.to_dict(),
    })

    try:
        while True:
            # Accept text (JSON) or binary frames
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if message["type"] == "websocket.disconnect":
                break

            # Parse frame data
            image_bgr = None
            if "bytes" in message and message["bytes"]:
                image_bgr = decode_frame(message["bytes"])
            elif "text" in message and message["text"]:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"error": "invalid_json"})
                    continue

                if payload.get("action") == "close":
                    break

                frame_data = payload.get("frame")
                if frame_data:
                    image_bgr = decode_frame(frame_data)

            if image_bgr is None:
                await websocket.send_json({"error": "frame_decode_failed", "frame_index": frame_index})
                continue

            # Process frame
            result = process_frame(image_bgr, frame_index=frame_index, frame_cache=frame_cache)
            frame_index += 1

            # Update capture guidance from pose
            pose = result.get("pose", {})
            yaw = pose.get("yaw")
            pitch = pose.get("pitch")
            target = capture_session.current_angle

            if target and result.get("pass") and check_angle_match(yaw, pitch, target):
                capture_session.mark_captured(target)

            pose_guidance = get_pose_guidance(yaw, pitch, target or "front") if target else []

            response: dict[str, Any] = {
                "event": "frame_result",
                "frame_index": frame_index,
                "pass": result.get("pass", False),
                "quality_score": result.get("quality_score", 0.0),
                "issues": result.get("issues", []),
                "guidance": list(set(result.get("guidance", []) + pose_guidance)),
                "face_detected": result.get("face_detected", False),
                "face_bbox": result.get("face_bbox"),
                "pose": pose,
                "skin_analysis": result.get("skin_analysis", {}),
                "capture": capture_session.to_dict(),
                "processing_ms": result.get("processing_ms"),
                "disclaimer": "AI-estimated visual indicators — not a clinical diagnosis.",
            }

            await websocket.send_json(response)

            # Update session state
            update_session(session_id, {
                "frames_processed": frame_index,
                "capture": capture_session.to_dict(),
                "status": "complete" if capture_session.complete else "active",
            })

            if capture_session.complete:
                await websocket.send_json({
                    "event": "capture_complete",
                    "session_id": session_id,
                    "capture": capture_session.to_dict(),
                })
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception as exc:
        logger.exception("WebSocket error: session=%s", session_id)
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:
            pass
    finally:
        close_session(session_id)
        logger.info("Scan session ended: %s, frames=%d", session_id, frame_index)


@router.get("/session/{session_id}")
async def get_scan_session(session_id: str):
    """Retrieve current state of a scan session."""
    from backend.app.services.realtime.scan_session_manager import get_session
    session = get_session(session_id)
    if session is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Session not found or expired")
    return session
