"""realtime_scan.py — WS /api/v1/realtime/scan WebSocket endpoint."""
from __future__ import annotations
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect

from backend.app.services.realtime.frame_processor import decode_frame, process_frame
from backend.app.services.realtime.capture_guidance import (
    CaptureSession, check_angle_match, get_pose_guidance,
)
from backend.app.services.realtime.scan_session_manager import (
    create_session, get_session, update_session, close_session,
)

logger = logging.getLogger("api.realtime_scan")
router = APIRouter(prefix="/api/v1/realtime", tags=["realtime-scan"])


@router.websocket("/scan")
async def realtime_scan_ws(
    websocket: WebSocket,
    session_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    angles: str | None = Query(default=None, description="Comma-separated capture angles to require"),
):
    """
    WebSocket endpoint for real-time guided face scanning.

    **Frame input** (either format):
    - Binary: raw JPEG/PNG bytes
    - Text JSON: `{"frame": "<base64>"}` or `{"action": "close"}`

    **Server events**:
    - `session_created` — on connect
    - `frame_result` — per-frame analysis with quality + guidance
    - `capture_complete` — all required angles captured
    - `error` — on decode/processing failure

    **Guidance values**: `hold_still`, `improve_lighting`, `reduce_lighting`,
    `move_closer`, `move_farther`, `turn_left`, `turn_right`, `tilt_up`,
    `tilt_down`, `look_straight`
    """
    await websocket.accept()

    required_angles = [a.strip() for a in angles.split(",")] if angles else None

    # Create or resume session
    if session_id:
        session = get_session(session_id)
        if session is None:
            await websocket.send_json({"event": "error", "reason": "session_not_found", "session_id": session_id})
            await websocket.close(code=4404)
            return
    else:
        session = create_session(user_id=user_id, angles=required_angles)
        session_id = session["session_id"]

    capture_session = CaptureSession(required_angles=required_angles or list(__import__("backend.app.services.realtime.capture_guidance", fromlist=["CAPTURE_ANGLES"]).CAPTURE_ANGLES))
    frame_cache: dict[str, Any] = {}
    frame_index: int = session.get("frames_processed", 0)

    await websocket.send_json({
        "event": "session_created",
        "session_id": session_id,
        "capture": capture_session.to_dict(),
    })

    try:
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if message.get("type") == "websocket.disconnect":
                break

            # Decode frame
            image_bgr = None
            if message.get("bytes"):
                image_bgr = decode_frame(message["bytes"])
            elif message.get("text"):
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"event": "error", "reason": "invalid_json"})
                    continue

                if payload.get("action") == "close":
                    break

                frame_data = payload.get("frame")
                if frame_data:
                    image_bgr = decode_frame(frame_data)

            if image_bgr is None:
                await websocket.send_json({"event": "error", "reason": "frame_decode_failed", "frame_index": frame_index})
                continue

            # Process frame
            result = process_frame(image_bgr, frame_index=frame_index, frame_cache=frame_cache)
            frame_index += 1

            # Update capture guidance from pose
            pose = result.get("pose", {})
            yaw, pitch = pose.get("yaw"), pose.get("pitch")
            target = capture_session.current_angle

            if target and result.get("pass") and check_angle_match(yaw, pitch, target):
                capture_session.mark_captured(target)

            pose_guidance = get_pose_guidance(yaw, pitch, target or "front") if target else []
            all_guidance = list(set(result.get("guidance", []) + pose_guidance))

            response: dict[str, Any] = {
                "event": "frame_result",
                "frame_index": frame_index,
                "pass": result.get("pass", False),
                "quality_score": result.get("quality_score", 0.0),
                "issues": result.get("issues", []),
                "guidance": all_guidance,
                "face_detected": result.get("face_detected", False),
                "face_bbox": result.get("face_bbox"),
                "pose": pose,
                "skin_analysis": result.get("skin_analysis", {}),
                "capture": capture_session.to_dict(),
                "processing_ms": result.get("processing_ms"),
                "disclaimer": "AI-estimated visual indicators — not a clinical diagnosis.",
            }
            await websocket.send_json(response)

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
        logger.info("WS disconnected: session=%s frames=%d", session_id, frame_index)
    except Exception as exc:
        logger.exception("WS error: session=%s", session_id)
        try:
            await websocket.send_json({"event": "error", "reason": str(exc)})
        except Exception:
            pass
    finally:
        close_session(session_id)


@router.get("/session/{session_id}", summary="Get scan session state")
async def get_scan_session(session_id: str):
    """Retrieve current state of a scan session by ID."""
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    return session
