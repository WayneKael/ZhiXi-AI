"""
知析 ZhiXi v3.0 — 证据级问答路由（强制多租户鉴权 + 统一对话历史落库 T02.4 / T29.1）

POST /evidence/ask        — 非流式，返回 JSON 并写入 conversations/chat_messages
POST /evidence/ask/stream — SSE 流式，text chunks + [[EVIDENCE_JSON]] 并落库
GET  /evidence/history    — 按 owner_mid 查询统一问答历史
"""
from datetime import datetime
import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_db_context
from app.models import Conversation, ChatMessage
from app.services.evidence_qa import ask_with_evidence, ask_with_evidence_stream
from app.utils import require_owner_mid

router = APIRouter(prefix="/evidence", tags=["证据级问答"])


# ── 请求 / 响应模型 ──────────────────────────────────────────

class EvidenceAskRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    bvid: Optional[str] = None
    conversation_id: Optional[int] = None
    source_type: str = "bilibili"
    page_cid: Optional[int] = None


class EvidenceItem(BaseModel):
    ref: int
    video_title: str = ""
    bvid: str = ""
    time: str = ""
    start_time: Optional[int] = None
    end_time: Optional[int] = None
    text: str = ""
    concept: str = ""
    claim: str = ""
    source_type: str = "bilibili"
    source_id: str = ""
    page_cid: Optional[int] = None
    modality_type: str = "subtitle"
    frame_url: Optional[str] = None


class EvidenceAskResponse(BaseModel):
    answer: str
    evidence: list[EvidenceItem] = []
    concept_count: int = 0
    grounding_status: str = "grounded"
    conversation_id: Optional[int] = None


async def _ensure_conversation(
    db: AsyncSession,
    owner_mid: int,
    session_id: str,
    question: str,
    conversation_id: Optional[int] = None,
    source_type: str = "bilibili",
    source_id: Optional[str] = None,
    page_cid: Optional[int] = None,
) -> Conversation:
    """获取或创建归属当前 owner_mid 的统一对话会话。"""
    if conversation_id is not None:
        res = await db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_mid == owner_mid,
            )
        )
        existing = res.scalar_one_or_none()
        if existing is not None:
            existing.updated_at = datetime.utcnow()
            return existing

    conv = Conversation(
        session_id=session_id,
        owner_mid=owner_mid,
        source_type=source_type or "bilibili",
        source_id=source_id,
        page_cid=page_cid,
        title=question[:80],
    )
    db.add(conv)
    await db.flush()
    return conv


async def _persist_qa_turn(
    db: AsyncSession,
    owner_mid: int,
    session_id: str,
    question: str,
    answer: str,
    evidence: list[dict],
    grounding_status: str,
    conversation_id: Optional[int] = None,
    source_type: str = "bilibili",
    source_id: Optional[str] = None,
    page_cid: Optional[int] = None,
) -> int:
    conv = await _ensure_conversation(
        db=db,
        owner_mid=owner_mid,
        session_id=session_id,
        question=question,
        conversation_id=conversation_id,
        source_type=source_type,
        source_id=source_id,
        page_cid=page_cid,
    )
    db.add(
        ChatMessage(
            conversation_id=conv.id,
            session_id=session_id,
            owner_mid=owner_mid,
            role="user",
            content=question,
        )
    )
    db.add(
        ChatMessage(
            conversation_id=conv.id,
            session_id=session_id,
            owner_mid=owner_mid,
            role="assistant",
            content=answer,
            sources_json=evidence,
            evidence_json=evidence,
            grounding_status=grounding_status,
        )
    )
    conv.updated_at = datetime.utcnow()
    await db.commit()
    return conv.id


# ── 路由 ──────────────────────────────────────────────────────

@router.post("/ask", response_model=EvidenceAskResponse)
async def evidence_ask(request: EvidenceAskRequest, db: AsyncSession = Depends(get_db)):
    """证据级问答（非流式，强制多租户鉴权并持久化写入 conversations/chat_messages）"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    owner_mid = await require_owner_mid(db, request.session_id)
    assert request.session_id is not None
    question = request.question.strip()

    try:
        result = await ask_with_evidence(
            db,
            question,
            request.session_id,
            bvid=request.bvid,
            owner_mid=owner_mid,
        )
        evidence_list = result.get("evidence") or []
        grounding_status = result.get("grounding_status") or (
            "grounded" if evidence_list else "insufficient"
        )
        conv_id = await _persist_qa_turn(
            db=db,
            owner_mid=owner_mid,
            session_id=request.session_id,
            question=question,
            answer=result.get("answer", ""),
            evidence=evidence_list,
            grounding_status=grounding_status,
            conversation_id=request.conversation_id,
            source_type=request.source_type,
            source_id=request.bvid,
            page_cid=request.page_cid,
        )
        # T19.1: 广播 EVIDENCE_LOCATED / EVIDENCE_INSUFFICIENT 真实业务事件 (C11)
        try:
            from app.services.buddy_protocol import buddy_manager
            if grounding_status == "insufficient":
                await buddy_manager.emit_event(
                    owner_mid=owner_mid,
                    event="EVIDENCE_INSUFFICIENT",
                    speech_text="当前课程资料未覆盖该问题，已诚实拒答避免编造。",
                    action_payload={"conversation_id": conv_id},
                )
            else:
                await buddy_manager.emit_event(
                    owner_mid=owner_mid,
                    event="EVIDENCE_LOCATED",
                    speech_text=f"已定位 {len(evidence_list)} 条课程原片证据，点击角标即可秒级跳播。",
                    action_payload={"conversation_id": conv_id, "evidence_count": len(evidence_list)},
                )
        except Exception:
            pass
        return EvidenceAskResponse(
            answer=result.get("answer", ""),
            evidence=evidence_list,
            concept_count=result.get("concept_count", 0),
            grounding_status=grounding_status,
            conversation_id=conv_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        logger.error(f"[EvidenceQA] 问答失败: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"证据级问答失败: {str(e)}")


@router.post("/ask/stream")
async def evidence_ask_stream(request: EvidenceAskRequest, db: AsyncSession = Depends(get_db)):
    """证据级问答（SSE 流式，强制多租户鉴权并在流结束后落库对话历史）"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    owner_mid = await require_owner_mid(db, request.session_id)
    assert request.session_id is not None
    question = request.question.strip()

    # 预先创建或锁定会话并写入用户提问，确保即使中途断开也可追溯
    conv = await _ensure_conversation(
        db=db,
        owner_mid=owner_mid,
        session_id=request.session_id,
        question=question,
        conversation_id=request.conversation_id,
        source_type=request.source_type,
        source_id=request.bvid,
        page_cid=request.page_cid,
    )
    db.add(
        ChatMessage(
            conversation_id=conv.id,
            session_id=request.session_id,
            owner_mid=owner_mid,
            role="user",
            content=question,
        )
    )
    await db.commit()
    conv_id = conv.id

    try:
        inner_gen = await ask_with_evidence_stream(
            db,
            question,
            request.session_id,
            bvid=request.bvid,
            owner_mid=owner_mid,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[EvidenceQA] 流式问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"证据级流式问答失败: {str(e)}")

    async def persisting_stream():
        answer_parts: list[str] = []
        parsed_evidence: list[dict] = []
        grounding_status = "grounded"
        stream_failed = False

        try:
            for chunk in inner_gen:
                if "[[EVIDENCE_JSON]]" in chunk:
                    before, after = chunk.split("[[EVIDENCE_JSON]]", 1)
                    if before:
                        answer_parts.append(before)
                    try:
                        payload = json.loads(after.strip())
                        parsed_evidence = payload.get("evidence") or []
                        grounding_status = payload.get("grounding_status") or (
                            "grounded" if parsed_evidence else "insufficient"
                        )
                        payload["conversation_id"] = conv_id
                        payload["grounding_status"] = grounding_status
                        chunk = f"{before}[[EVIDENCE_JSON]]{json.dumps(payload, ensure_ascii=False)}"
                    except Exception:
                        pass
                else:
                    answer_parts.append(chunk)
                yield chunk
        except Exception as stream_err:
            stream_failed = True
            logger.error(f"[EvidenceQA] 流式传输中断: {stream_err}")
            err_payload = {
                "evidence": [],
                "concept_count": 0,
                "grounding_status": "insufficient",
                "conversation_id": conv_id,
                "error": "stream_interrupted",
            }
            yield f"\n[[EVIDENCE_JSON]]{json.dumps(err_payload, ensure_ascii=False)}"

        full_answer = "".join(answer_parts).strip()
        if full_answer and not stream_failed:
            try:
                async with get_db_context() as save_db:
                    save_db.add(
                        ChatMessage(
                            conversation_id=conv_id,
                            session_id=request.session_id,
                            owner_mid=owner_mid,
                            role="assistant",
                            content=full_answer,
                            sources_json=parsed_evidence,
                            evidence_json=parsed_evidence,
                            grounding_status=grounding_status,
                        )
                    )
                    c_row = await save_db.get(Conversation, conv_id)
                    if c_row:
                        c_row.updated_at = datetime.utcnow()
                    await save_db.commit()
            except Exception as save_err:
                logger.warning(f"[EvidenceQA] 流式历史落库失败: {save_err}")
            try:
                from app.services.buddy_protocol import buddy_manager
                ev_name = "EVIDENCE_INSUFFICIENT" if grounding_status == "insufficient" else "EVIDENCE_LOCATED"
                await buddy_manager.emit_event(
                    owner_mid=owner_mid,
                    event=ev_name,
                    speech_text="证据定位完成" if ev_name == "EVIDENCE_LOCATED" else "课程资料未覆盖该问题",
                    action_payload={"conversation_id": conv_id, "evidence_count": len(parsed_evidence)},
                )
            except Exception:
                pass

    return StreamingResponse(persisting_stream(), media_type="text/plain; charset=utf-8")


@router.get("/history")
async def get_evidence_history(
    session_id: Optional[str] = Query(None, description="会话ID"),
    bvid: Optional[str] = Query(None, description="可选：按视频 source_id/bvid 筛选"),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """查询当前用户的统一证据问答历史（按 owner_mid 隔离，支持跨刷新续问）"""
    owner_mid = await require_owner_mid(db, session_id)
    stmt = (
        select(Conversation)
        .where(Conversation.owner_mid == owner_mid)
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
    )
    if bvid:
        stmt = stmt.where(Conversation.source_id == bvid)
    res = await db.execute(stmt)
    convs = res.scalars().all()

    items = []
    for conv in convs:
        msg_res = await db.execute(
            select(ChatMessage)
            .where(
                ChatMessage.conversation_id == conv.id,
                ChatMessage.owner_mid == owner_mid,
            )
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        messages = [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "grounding_status": m.grounding_status,
                "evidence": m.evidence_json if m.evidence_json is not None else (m.sources_json or []),
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msg_res.scalars().all()
        ]
        items.append({
            "id": conv.id,
            "title": conv.title,
            "source_type": conv.source_type,
            "source_id": conv.source_id,
            "page_cid": conv.page_cid,
            "updated_at": conv.updated_at.isoformat() if conv.updated_at else None,
            "messages": messages,
        })
    return {"items": items, "count": len(items)}
