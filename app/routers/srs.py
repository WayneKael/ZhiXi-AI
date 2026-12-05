"""
知析 ZhiXi — 间隔重复路由（层级 SRS，含评分范围校验与节点归属隔离 T03.1/T03.2）
"""
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database import get_db
from app.models import SRSRecord, KnowledgeNode
from app.routers.knowledge import get_graph
from app.services.srs import record_review, record_review_basic, get_due_reviews, get_stats
from app.utils import require_owner_mid

router = APIRouter(prefix="/srs", tags=["间隔重复"])


async def _seed_srs_from_graph(db: AsyncSession, session_id: str, owner_mid: int, limit: int = 30) -> int:
    """从收藏视频的知识图谱节点自动创建初始 SRS 记录（只基于收藏视频，按 owner_mid 隔离）"""
    from app.services.graph_store import GraphStore
    from app.config import settings
    from datetime import datetime, timedelta

    graph = GraphStore(graph_path=settings.graph_persist_path)
    await graph.load_from_db_favorites_only(db, owner_mid=owner_mid, session_id=session_id)

    all_nodes = graph.all_nodes()
    if not all_nodes:
        return 0

    from app.services.srs import _is_valid_review_node
    qualified = [
        n for n in all_nodes
        if n.get("review_status") != "rejected"
        and _is_valid_review_node(n.get("name", ""), n.get("definition", ""))
    ]
    qualified.sort(key=lambda n: -n.get("source_count", 0))

    seen_names = {}
    deduped = []
    for n in qualified:
        key = (n.get("normalized_name") or n.get("name", "")).strip().lower()
        if key not in seen_names:
            seen_names[key] = n
            deduped.append(n)

    now = datetime.utcnow()
    count = 0
    for n in deduped[:limit]:
        node_id = n["id"]
        import random
        random.seed(node_id)
        record = SRSRecord(
            session_id=session_id,
            node_id=node_id,
            easiness_factor=2.5,
            interval_days=1.0,
            repetitions=0,
            next_review_date=now - timedelta(days=random.randint(0, 2)),
            implicit_review=False,
        )
        db.add(record)
        count += 1

    if count > 0:
        await db.commit()
        logger.info(f"SRS 种子化完成: {count} 条初始记录 (session={session_id})")

    return count


class ReviewRequest(BaseModel):
    session_id: str
    node_id: int
    quality: int = Field(..., ge=0, le=5, description="SM-2 复习掌握度评分 0-5")


@router.get("/due")
async def due_reviews(
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """获取待复习的知识点列表（强制会话鉴权，无记录时自动种子化）"""
    owner_mid = await require_owner_mid(db, session_id)
    assert session_id is not None
    items = await get_due_reviews(db, session_id)
    if not items:
        seeded = await _seed_srs_from_graph(db, session_id, owner_mid=owner_mid)
        if seeded:
            items = await get_due_reviews(db, session_id)
    if items:
        try:
            from app.services.buddy_protocol import buddy_manager
            await buddy_manager.emit_event(
                owner_mid=owner_mid,
                event="SRS_DUE_LOADED",
                speech_text=f"今天有 {len(items)} 个知识点待复习，趁热打铁巩固一下吧！",
                action_payload={"due_count": len(items)},
            )
        except Exception:
            pass
    return {"items": items, "count": len(items)}


@router.post("/review")
async def submit_review(
    req: ReviewRequest,
    db: AsyncSession = Depends(get_db),
):
    """提交复习结果（校验会话有效性、评分 0-5 范围及目标节点归属权）"""
    owner_mid = await require_owner_mid(db, req.session_id)

    owned_node_id = await db.scalar(
        select(KnowledgeNode.id).where(
            KnowledgeNode.id == req.node_id,
            KnowledgeNode.owner_mid == owner_mid,
        )
    )
    if owned_node_id is None:
        raise HTTPException(status_code=404, detail="知识点不存在或无权访问")

    try:
        graph = get_graph()
        result = await record_review(
            db, req.session_id, req.node_id, req.quality, graph
        )
    except Exception as e:
        await db.rollback()
        logger.warning(f"SRS graph review failed, falling back to basic review: {e}")
        result = await record_review_basic(db, req.session_id, req.node_id, req.quality)

    # T30.2: SRS 复习完成后自动事件驱动增量刷新记忆节点与掌握度
    try:
        from app.services.memory.consolidation import sync_user_memory_delta
        await sync_user_memory_delta(
            db=db,
            owner_mid=owner_mid,
            affected_node_ids=[req.node_id],
            session_id=req.session_id,
            event_type="srs_review",
            quality=req.quality,
        )
    except Exception as sync_err:
        logger.warning(f"SRS incremental memory sync skipped: {sync_err}")

    return result


@router.get("/stats")
async def srs_stats(
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """获取 SRS 统计信息（强制会话鉴权）"""
    await require_owner_mid(db, session_id)
    assert session_id is not None
    stats = await get_stats(db, session_id)
    return stats
