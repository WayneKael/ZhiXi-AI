"""
知析 ZhiXi v3.0 — 华为小艺开放平台「云 A2A」四生命周期标准路由 (契约 C09 / T26.2)

- GET  /harmony-agent/agent-card
- GET  /harmony-agent/skills
- POST /harmony-agent/cloud-a2a/init
- POST /harmony-agent/cloud-a2a/chat           (支持同步 JSON 与 stream=true SSE)
- POST /harmony-agent/cloud-a2a/clear-context
- POST /harmony-agent/cloud-a2a/terminate
"""
from __future__ import annotations

from datetime import datetime
import hmac
import json
from typing import Any, Optional
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.services.harmony_agent import AGENT_CARD, AGENT_SKILLS, execute_celia_skill
from app.services.llm_provider import is_valid_secret
from app.services.state_store import state_store
from app.utils import resolve_owner_mid

router = APIRouter(prefix="/harmony-agent", tags=["小艺云A2A"])

CELIA_SESSION_TTL = 86400


def _celia_session_key(conversation_id: str) -> str:
    return f"zhixi:celia:conv:{conversation_id}"


def _verify_bearer_token(authorization: Optional[str] = Header(default=None)) -> str:
    """常量时间校验 Authorization: Bearer <HARMONY_AGENT_BEARER_TOKEN>"""
    expected = (getattr(settings, "harmony_agent_bearer_token", "") or "").strip()
    if not is_valid_secret(expected):
        raise HTTPException(status_code=401, detail="服务端尚未配置有效的小艺云 A2A Bearer Token")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="缺少 Authorization: Bearer 令牌")
    provided = authorization[len("Bearer "):].strip()
    if not provided:
        raise HTTPException(status_code=401, detail="Bearer 令牌为空")
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Bearer 令牌鉴权失败")
    return provided


class CloudA2AInitRequest(BaseModel):
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    session_id: Optional[str] = "demo_session"
    metadata: dict[str, Any] = Field(default_factory=dict)


class CloudA2AChatRequest(BaseModel):
    conversation_id: str
    query: Optional[str] = None
    message: Optional[str] = None
    session_id: Optional[str] = None
    stream: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class CloudA2AConversationRequest(BaseModel):
    conversation_id: str
    reason: Optional[str] = None


@router.get("/agent-card")
async def get_agent_card():
    return AGENT_CARD


@router.get("/skills")
async def list_agent_skills():
    return {"agent": AGENT_CARD["name"], "skills": AGENT_SKILLS, "count": len(AGENT_SKILLS)}


@router.post("/cloud-a2a/init")
async def cloud_a2a_init(
    req: CloudA2AInitRequest,
    _token: str = Depends(_verify_bearer_token),
    db: AsyncSession = Depends(get_db),
):
    """初始化小艺云 A2A 会话上下文"""
    conv_id = (req.conversation_id or "").strip() or f"celia_{uuid.uuid4().hex}"
    session_id = (req.session_id or "demo_session").strip()
    owner_mid = await resolve_owner_mid(db, session_id)
    if owner_mid is None:
        owner_mid = 0 if getattr(settings, "demo_mode_enabled", True) else -1
    if owner_mid < 0:
        raise HTTPException(status_code=401, detail="无效的知析用户会话")

    now = datetime.utcnow().isoformat()
    state = {
        "conversation_id": conv_id,
        "user_id": req.user_id or "",
        "session_id": session_id,
        "owner_mid": owner_mid,
        "status": "active",
        "history": [],
        "created_at": now,
        "updated_at": now,
    }
    await state_store.set_json(_celia_session_key(conv_id), state, ttl_seconds=CELIA_SESSION_TTL)
    return {
        "code": 0,
        "status": "initialized",
        "conversation_id": conv_id,
        "agent": AGENT_CARD["name"],
        "skills_count": len(AGENT_SKILLS),
        "created_at": now,
    }


@router.post("/cloud-a2a/chat")
async def cloud_a2a_chat(
    req: CloudA2AChatRequest,
    _token: str = Depends(_verify_bearer_token),
    db: AsyncSession = Depends(get_db),
):
    """小艺云 A2A 对话端点（支持同步 JSON 与 stream=true SSE 增量流式推送）"""
    conv_id = (req.conversation_id or "").strip()
    if not conv_id:
        raise HTTPException(status_code=400, detail="conversation_id 不能为空")

    user_text = (req.query or req.message or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="query 或 message 不能为空")

    state = await state_store.get_json(_celia_session_key(conv_id))
    if state is None:
        # 容错：若上游直接发 chat 未先调 init，自动创建受控会话
        session_id = (req.session_id or "demo_session").strip()
        owner_mid = await resolve_owner_mid(db, session_id)
        if owner_mid is None:
            owner_mid = 0 if getattr(settings, "demo_mode_enabled", True) else -1
        if owner_mid < 0:
            raise HTTPException(status_code=401, detail="无效的知析用户会话")
        state = {
            "conversation_id": conv_id,
            "session_id": session_id,
            "owner_mid": owner_mid,
            "status": "active",
            "history": [],
            "created_at": datetime.utcnow().isoformat(),
        }
    else:
        owner_mid = int(state.get("owner_mid", 0))
        session_id = str(state.get("session_id") or req.session_id or "demo_session")

    task_id = f"task_{uuid.uuid4().hex[:12]}"
    skill_res = await execute_celia_skill(
        db=db,
        query=user_text,
        owner_mid=owner_mid,
        session_id=session_id,
    )

    history = list(state.get("history") or [])
    history.append({"role": "user", "content": user_text, "ts": datetime.utcnow().isoformat()})
    history.append({
        "role": "assistant",
        "content": skill_res["reply"],
        "skill_used": skill_res["skill_used"],
        "ts": datetime.utcnow().isoformat(),
    })
    state["history"] = history[-20:]
    state["updated_at"] = datetime.utcnow().isoformat()
    await state_store.set_json(_celia_session_key(conv_id), state, ttl_seconds=CELIA_SESSION_TTL)

    response_payload = {
        "code": 0,
        "status": "completed",
        "conversation_id": conv_id,
        "task_id": task_id,
        "skill_used": skill_res["skill_used"],
        "reply": skill_res["reply"],
        "citations": skill_res["citations"],
        "artifacts": skill_res["artifacts"],
        "turn_count": len(state["history"]) // 2,
    }

    if not req.stream:
        return response_payload

    async def sse_generator():
        reply_text = skill_res["reply"]
        step = 32
        for i in range(0, max(len(reply_text), 1), step):
            delta = reply_text[i:i + step]
            frame = {
                "event": "delta",
                "conversation_id": conv_id,
                "task_id": task_id,
                "delta": delta,
            }
            yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
        final_frame = {
            "event": "completed",
            **response_payload,
        }
        yield f"data: {json.dumps(final_frame, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


@router.post("/cloud-a2a/clear-context")
async def cloud_a2a_clear_context(
    req: CloudA2AConversationRequest,
    _token: str = Depends(_verify_bearer_token),
):
    """清空指定云 A2A 会话的多轮历史上下文（保留会话本身）"""
    conv_id = (req.conversation_id or "").strip()
    state = await state_store.get_json(_celia_session_key(conv_id))
    if state is None:
        raise HTTPException(status_code=404, detail="会话不存在或已终止")
    state["history"] = []
    state["updated_at"] = datetime.utcnow().isoformat()
    await state_store.set_json(_celia_session_key(conv_id), state, ttl_seconds=CELIA_SESSION_TTL)
    return {
        "code": 0,
        "status": "context_cleared",
        "conversation_id": conv_id,
        "turn_count": 0,
    }


@router.post("/cloud-a2a/terminate")
async def cloud_a2a_terminate(
    req: CloudA2AConversationRequest,
    _token: str = Depends(_verify_bearer_token),
):
    """终止并销毁小艺云 A2A 会话"""
    conv_id = (req.conversation_id or "").strip()
    existed = await state_store.pop_json(_celia_session_key(conv_id))
    return {
        "code": 0,
        "status": "terminated",
        "conversation_id": conv_id,
        "existed": existed is not None,
    }
