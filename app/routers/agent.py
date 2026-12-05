"""
知析 ZhiXi — 智能体路由 (Jingyu: 加用户记忆持久化)

POST /agent/ask          — 工具调用智能体回答（自动保存对话）
GET  /agent/conversations — 获取用户对话历史
GET  /agent/suggestions   — 获取基于用户知识库的推荐问题
"""
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select, func, desc, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Conversation, ChatMessage
from app.services.agent import KnowledgeAgent
from app.utils import require_owner_mid

router = APIRouter(prefix="/agent", tags=["智能体"])


class AgentAskRequest(BaseModel):
    question: str
    session_id: str | None = None
    conversation_id: int | None = None  # Jingyu: 支持继续已有对话


class AgentAskResponse(BaseModel):
    answer: str
    conversation_id: int
    citations: list[dict] = []


class RenameConversationRequest(BaseModel):
    session_id: Optional[str] = None
    title: str


@router.post("/ask")
async def agent_ask(request: AgentAskRequest, db: AsyncSession = Depends(get_db)):
    """智能体问答：自主调用工具检索本会话知识库后作答，自动保存至统一对话历史表（严格按 owner_mid 隔离）。"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    owner_mid = await require_owner_mid(db, request.session_id)
    assert request.session_id is not None

    # 自动创建或按 owner_mid 复用对话（支持跨端续问 T29.1）
    conv_id = request.conversation_id
    if not conv_id:
        conv = Conversation(
            session_id=request.session_id,
            owner_mid=owner_mid,
            title=request.question.strip()[:50],
        )
        db.add(conv)
        await db.commit()
        await db.refresh(conv)
        conv_id = conv.id
    else:
        result = await db.execute(
            select(Conversation).where(
                Conversation.id == conv_id,
                Conversation.owner_mid == owner_mid,
            )
        )
        conv = result.scalar_one_or_none()
        if not conv:
            raise HTTPException(status_code=404, detail="对话不存在或无权访问")

    user_msg = ChatMessage(
        conversation_id=conv_id,
        session_id=request.session_id,
        owner_mid=owner_mid,
        role="user",
        content=request.question.strip(),
    )
    db.add(user_msg)
    await db.commit()

    agent = KnowledgeAgent(db, request.session_id)
    try:
        result = await agent.run(request.question.strip())
    except Exception as e:
        logger.error(f"智能体执行失败: {e}")
        raise HTTPException(status_code=500, detail="智能体执行失败，请稍后重试")

    citations = result.get("citations") or []
    assistant_msg = ChatMessage(
        conversation_id=conv_id,
        session_id=request.session_id,
        owner_mid=owner_mid,
        role="assistant",
        content=result["answer"],
        sources_json=citations,
        evidence_json=citations,
        grounding_status="grounded" if citations else "partial_supplement",
    )
    db.add(assistant_msg)

    conv.updated_at = datetime.utcnow()
    await db.commit()

    return AgentAskResponse(
        answer=result["answer"],
        conversation_id=conv_id,
        citations=citations,
    )


@router.get("/conversations")
async def list_conversations(
    session_id: Optional[str] = Query(None, description="会话ID"),
    limit: int = Query(20, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
):
    """获取当前用户的统一对话历史列表（强制 owner_mid 隔离）"""
    owner_mid = await require_owner_mid(db, session_id)

    query = (
        select(Conversation)
        .where(Conversation.owner_mid == owner_mid)
        .order_by(desc(Conversation.updated_at))
        .limit(limit)
    )
    result = await db.execute(query)
    conversations = result.scalars().all()

    out = []
    for conv in conversations:
        msg_count_result = await db.execute(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.conversation_id == conv.id
            )
        )
        msg_count = msg_count_result.scalar() or 0

        msgs_result = await db.execute(
            select(ChatMessage).where(
                ChatMessage.conversation_id == conv.id
            ).order_by(ChatMessage.created_at, ChatMessage.id).limit(50)
        )
        messages = [
            {
                "role": m.role,
                "content": m.content,
                "evidence": m.evidence_json if m.evidence_json is not None else (m.sources_json or []),
                "grounding_status": m.grounding_status,
            }
            for m in msgs_result.scalars().all()
        ]

        out.append({
            "id": conv.id,
            "title": conv.title,
            "source_type": conv.source_type,
            "source_id": conv.source_id,
            "page_cid": conv.page_cid,
            "message_count": msg_count,
            "messages": messages,
            "created_at": conv.created_at.isoformat() if conv.created_at else "",
            "updated_at": conv.updated_at.isoformat() if conv.updated_at else "",
        })

    return {"conversations": out, "total": len(out)}


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: int,
    req: RenameConversationRequest,
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """重命名当前用户的统一对话会话（严格校验 owner_mid 归属 T29.1）"""
    sid = req.session_id or session_id
    owner_mid = await require_owner_mid(db, sid)
    new_title = (req.title or "").strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="对话标题不能为空")

    conv = (
        await db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_mid == owner_mid,
            )
        )
    ).scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在或无权访问")

    conv.title = new_title[:100]
    conv.updated_at = datetime.utcnow()
    await db.commit()
    return {"id": conv.id, "title": conv.title, "updated_at": conv.updated_at.isoformat()}


@router.delete("/conversations/{conversation_id}")
async def delete_agent_conversation(
    conversation_id: int,
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """删除当前用户的统一对话会话（严格校验 owner_mid 归属 T29.1）"""
    owner_mid = await require_owner_mid(db, session_id)
    conv = (
        await db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_mid == owner_mid,
            )
        )
    ).scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在或无权访问")
    await db.execute(delete(ChatMessage).where(ChatMessage.conversation_id == conversation_id))
    await db.delete(conv)
    await db.commit()
    return {"message": "对话已删除", "id": conversation_id}


@router.get("/suggestions")
async def get_suggestions(
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """基于当前用户知识库生成推荐问题（强制鉴权隔离）"""
    await require_owner_mid(db, session_id)
    from app.routers.tree import _load_graph_store

    try:
        gs = await _load_graph_store(db, session_id=session_id)
        if gs.graph is None or gs.graph.number_of_nodes() == 0:
            return {"suggestions": [
                "我的知识库中有哪些核心概念",
                "帮我总结知识库的主要内容",
                "推荐一个学习路径",
                "列出置信度最高的知识点",
            ]}

        nodes_data = []
        for node_id in gs.graph.nodes():
            node = gs.graph.nodes[node_id]
            nodes_data.append({
                "id": node_id,
                "name": node.get("name", ""),
                "node_type": node.get("node_type", "concept"),
                "difficulty": node.get("difficulty", 1),
            })

        concepts = [n for n in nodes_data if n["node_type"] == "concept"]
        suggestions = []
        for c in concepts[:4]:
            suggestions.append(f"请详细解释「{c['name']}」这个概念")
        if len(concepts) >= 2:
            suggestions.append(f"我的知识库中这些概念之间有什么关系？")
        suggestions.append("根据我的知识库推荐一个学习路径")

        return {"suggestions": suggestions[:6]}

    except Exception as e:
        logger.warning(f"生成建议失败: {e}")
        return {"suggestions": [
            "我的知识库中有哪些核心概念",
            "帮我总结知识库的主要内容",
        ]}
