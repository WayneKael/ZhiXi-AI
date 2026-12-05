"""
知析 ZhiXi v3.0 — 软硬同源 Buddy WebSocket 通道 (契约 C11 / T19.1)

- WS  /ws/buddy?session_id=...        — 实时推送标准 BuddyEvent JSON 帧
- GET /ws/buddy/latest?session_id=... — HTTP 轮询降级读取最新事件
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_db_context
from app.services.buddy_protocol import buddy_manager
from app.utils import require_owner_mid, resolve_owner_mid

router = APIRouter(tags=["软硬同源学伴"])


@router.websocket("/ws/buddy")
async def buddy_websocket(
    websocket: WebSocket,
    session_id: Optional[str] = Query(None),
):
    async with get_db_context() as db:
        owner_mid = await resolve_owner_mid(db, session_id)
    if owner_mid is None:
        await websocket.close(code=4401, reason="Unauthorized session")
        return

    await buddy_manager.connect(owner_mid, websocket)
    try:
        await websocket.send_json({
            "event": "FOCUS_TICK",
            "emotion": "idle",
            "led_mode": "dim_mint",
            "speech_text": "",
            "action_payload": {"connected": True, "owner_mid": owner_mid},
        })
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"event": "FOCUS_TICK", "emotion": "idle", "led_mode": "dim_mint", "speech_text": "", "action_payload": {"pong": True}})
    except WebSocketDisconnect:
        buddy_manager.disconnect(owner_mid, websocket)
    except Exception:
        buddy_manager.disconnect(owner_mid, websocket)


@router.get("/ws/buddy/latest")
async def get_latest_buddy_event(
    session_id: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """WebSocket 不可用时的轮询降级接口"""
    owner_mid = await require_owner_mid(db, session_id)
    last_event = await buddy_manager.get_last_event(owner_mid)
    return {"owner_mid": owner_mid, "event": last_event}
