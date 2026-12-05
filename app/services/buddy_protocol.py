"""
知析 ZhiXi v3.0 — 软硬同源 BuddyEvent 协议与实时推送管理器 (契约 C11 / T19.1)

Web 端虚拟弧面屏（书包仓鼠 2.0）与下一阶段桌面实体伴学硬件共用同一套标准帧协议。
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from fastapi import WebSocket
from loguru import logger
from pydantic import BaseModel, Field

from app.services.state_store import state_store

BuddyEventType = Literal[
    "COMPILE_PROGRESS",
    "EVIDENCE_LOCATED",
    "EVIDENCE_INSUFFICIENT",
    "SRS_DUE_LOADED",
    "REMEDIATION_PASSED",
    "FOCUS_TICK",
]

BuddyEmotion = Literal[
    "idle",
    "compiling",
    "located",
    "insufficient",
    "review_due",
    "celebrate",
]

EVENT_DEFAULTS: dict[str, tuple[str, str]] = {
    "COMPILE_PROGRESS": ("compiling", "breathing_mint"),
    "EVIDENCE_LOCATED": ("located", "solid_mint"),
    "EVIDENCE_INSUFFICIENT": ("insufficient", "soft_amber"),
    "SRS_DUE_LOADED": ("review_due", "pulse_teal"),
    "REMEDIATION_PASSED": ("celebrate", "rainbow_spark"),
    "FOCUS_TICK": ("idle", "dim_mint"),
}


class BuddyEvent(BaseModel):
    event: BuddyEventType
    emotion: BuddyEmotion = "idle"
    led_mode: str = "dim_mint"
    speech_text: str = ""
    action_payload: dict[str, Any] = Field(default_factory=dict)
    ts: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class BuddyConnectionManager:
    """按 owner_mid 管理活跃 WebSocket 连接，并缓存最近事件支持轮询降级。"""

    def __init__(self) -> None:
        self._connections: dict[int, set[WebSocket]] = {}

    async def connect(self, owner_mid: int, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.setdefault(owner_mid, set()).add(websocket)

    def disconnect(self, owner_mid: int, websocket: WebSocket) -> None:
        conns = self._connections.get(owner_mid)
        if conns:
            conns.discard(websocket)
            if not conns:
                self._connections.pop(owner_mid, None)

    async def emit_event(
        self,
        owner_mid: int,
        event: BuddyEventType,
        speech_text: str = "",
        action_payload: Optional[dict[str, Any]] = None,
        emotion: Optional[BuddyEmotion] = None,
        led_mode: Optional[str] = None,
    ) -> BuddyEvent:
        default_emotion, default_led = EVENT_DEFAULTS.get(event, ("idle", "dim_mint"))
        frame = BuddyEvent(
            event=event,
            emotion=emotion or default_emotion,  # type: ignore[arg-type]
            led_mode=led_mode or default_led,
            speech_text=speech_text,
            action_payload=action_payload or {},
        )
        payload = frame.model_dump()

        # 缓存最近一次事件用于 HTTP 轮询降级
        await state_store.set_json(f"zhixi:buddy:last:{owner_mid}", payload, ttl_seconds=3600)

        conns = list(self._connections.get(owner_mid, ()))
        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_json(payload)
            except Exception as e:
                logger.debug(f"Buddy WS send failed for owner {owner_mid}: {e}")
                dead.append(ws)
        for ws in dead:
            self.disconnect(owner_mid, ws)
        return frame

    async def get_last_event(self, owner_mid: int) -> Optional[dict[str, Any]]:
        return await state_store.get_json(f"zhixi:buddy:last:{owner_mid}")


buddy_manager = BuddyConnectionManager()
