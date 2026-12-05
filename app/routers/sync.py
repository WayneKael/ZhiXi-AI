"""
知析 ZhiXi v3.0 — 多端历史、播放断点与偏好增量同步路由（契约 C10 / T31.1）

- GET  /sync/snapshot          — 首次全量快照（最近断点、统一历史会话摘要、待复习数、偏好）
- GET  /sync/changes?since=... — 按 updated_at 游标增量返回
- POST /sync/progress          — 播放断点幂等上报（含时间戳防倒退）
- PUT  /sync/preferences       — 用户主题/Buddy 免打扰偏好云同步
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Conversation, KnowledgeNode, LearningProgress, SRSRecord, UserPreference
from app.utils import require_owner_mid

router = APIRouter(prefix="/sync", tags=["多端同步"])


class ProgressSyncRequest(BaseModel):
    session_id: str
    source_type: str = "bilibili"
    source_id: str
    page_cid: int = 0
    last_position_sec: float = Field(..., ge=0.0)
    duration_sec: Optional[float] = Field(default=None, ge=0.0)
    progress_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    client_updated_at: Optional[str] = None


class PreferenceSyncRequest(BaseModel):
    session_id: str
    theme_mode: Optional[str] = None
    buddy_skin: Optional[str] = None
    buddy_muted: Optional[bool] = None
    buddy_minimized: Optional[bool] = None
    dnd_enabled: Optional[bool] = None


def _parse_iso_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    try:
        return datetime.fromisoformat(cleaned).replace(tzinfo=None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"无效的时间游标格式: {raw}") from e


def _serialize_progress(row: LearningProgress) -> dict:
    return {
        "source_type": row.source_type,
        "source_id": row.source_id,
        "page_cid": row.page_cid,
        "last_position_sec": row.last_position_sec,
        "duration_sec": row.duration_sec,
        "progress_pct": row.progress_pct,
        "client_updated_at": row.client_updated_at.isoformat() if row.client_updated_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _serialize_pref(pref: Optional[UserPreference]) -> dict:
    if not pref:
        return {
            "theme_mode": "light",
            "buddy_skin": "hamster",
            "buddy_muted": False,
            "buddy_minimized": False,
            "dnd_enabled": False,
            "updated_at": None,
        }
    return {
        "theme_mode": pref.theme_mode,
        "buddy_skin": pref.buddy_skin,
        "buddy_muted": pref.buddy_muted,
        "buddy_minimized": pref.buddy_minimized,
        "dnd_enabled": pref.dnd_enabled,
        "updated_at": pref.updated_at.isoformat() if pref.updated_at else None,
    }


@router.get("/snapshot")
async def get_sync_snapshot(
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """首次全量拉取：最近学习断点、统一历史会话摘要、待复习数与用户偏好（按 owner_mid 隔离）"""
    owner_mid = await require_owner_mid(db, session_id)
    now = datetime.utcnow()

    prog_res = await db.execute(
        select(LearningProgress)
        .where(LearningProgress.owner_mid == owner_mid)
        .order_by(LearningProgress.updated_at.desc())
        .limit(50)
    )
    progress_items = [_serialize_progress(r) for r in prog_res.scalars().all()]

    conv_res = await db.execute(
        select(Conversation)
        .where(Conversation.owner_mid == owner_mid)
        .order_by(Conversation.updated_at.desc())
        .limit(30)
    )
    conv_items = [
        {
            "id": c.id,
            "title": c.title,
            "source_type": c.source_type,
            "source_id": c.source_id,
            "page_cid": c.page_cid,
            "updated_at": c.updated_at.isoformat() if c.updated_at else None,
        }
        for c in conv_res.scalars().all()
    ]

    pref_res = await db.execute(
        select(UserPreference).where(UserPreference.owner_mid == owner_mid)
    )
    pref = pref_res.scalar_one_or_none()

    due_count = await db.scalar(
        select(func.count(func.distinct(SRSRecord.node_id)))
        .select_from(SRSRecord)
        .join(KnowledgeNode, KnowledgeNode.id == SRSRecord.node_id)
        .where(
            KnowledgeNode.owner_mid == owner_mid,
            SRSRecord.next_review_date <= now,
        )
    ) or 0

    return {
        "cursor": now.isoformat(),
        "owner_mid": owner_mid,
        "progress": progress_items,
        "conversations": conv_items,
        "due_reviews_count": int(due_count),
        "preferences": _serialize_pref(pref),
    }


@router.get("/changes")
async def get_sync_changes(
    since: str = Query(..., description="ISO 8601 上次同步游标"),
    session_id: Optional[str] = Query(None, description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """按 updated_at 增量返回当前用户的新断点、新会话及偏好变更"""
    owner_mid = await require_owner_mid(db, session_id)
    since_dt = _parse_iso_dt(since)
    assert since_dt is not None
    now = datetime.utcnow()

    prog_res = await db.execute(
        select(LearningProgress)
        .where(
            LearningProgress.owner_mid == owner_mid,
            LearningProgress.updated_at > since_dt,
        )
        .order_by(LearningProgress.updated_at.asc())
        .limit(100)
    )
    progress_items = [_serialize_progress(r) for r in prog_res.scalars().all()]

    conv_res = await db.execute(
        select(Conversation)
        .where(
            Conversation.owner_mid == owner_mid,
            Conversation.updated_at > since_dt,
        )
        .order_by(Conversation.updated_at.asc())
        .limit(100)
    )
    conv_items = [
        {
            "id": c.id,
            "title": c.title,
            "source_type": c.source_type,
            "source_id": c.source_id,
            "page_cid": c.page_cid,
            "updated_at": c.updated_at.isoformat() if c.updated_at else None,
        }
        for c in conv_res.scalars().all()
    ]

    pref_res = await db.execute(
        select(UserPreference).where(
            UserPreference.owner_mid == owner_mid,
            UserPreference.updated_at > since_dt,
        )
    )
    pref = pref_res.scalar_one_or_none()

    return {
        "cursor": now.isoformat(),
        "since": since,
        "progress": progress_items,
        "conversations": conv_items,
        "preferences": _serialize_pref(pref) if pref else None,
    }


@router.post("/progress")
async def upsert_learning_progress(
    req: ProgressSyncRequest,
    db: AsyncSession = Depends(get_db),
):
    """上报多平台学习播放断点（防倒退时间戳幂等保护）"""
    owner_mid = await require_owner_mid(db, req.session_id)
    client_dt = _parse_iso_dt(req.client_updated_at) or datetime.utcnow()
    now = datetime.utcnow()

    pct = req.progress_pct
    if pct is None:
        if req.duration_sec and req.duration_sec > 0:
            pct = round(min(100.0, (req.last_position_sec / req.duration_sec) * 100.0), 2)
        else:
            pct = 0.0

    res = await db.execute(
        select(LearningProgress).where(
            LearningProgress.owner_mid == owner_mid,
            LearningProgress.source_type == req.source_type,
            LearningProgress.source_id == req.source_id,
            LearningProgress.page_cid == req.page_cid,
        )
    )
    row = res.scalar_one_or_none()
    if row is not None:
        if row.client_updated_at and client_dt < row.client_updated_at:
            return {"ignored": True, "reason": "stale_timestamp", "progress": _serialize_progress(row)}
        row.last_position_sec = req.last_position_sec
        if req.duration_sec is not None:
            row.duration_sec = req.duration_sec
        row.progress_pct = pct
        row.client_updated_at = client_dt
        row.updated_at = now
    else:
        row = LearningProgress(
            owner_mid=owner_mid,
            source_type=req.source_type,
            source_id=req.source_id,
            page_cid=req.page_cid,
            last_position_sec=req.last_position_sec,
            duration_sec=req.duration_sec,
            progress_pct=pct,
            client_updated_at=client_dt,
            updated_at=now,
        )
        db.add(row)

    await db.commit()
    return {"ignored": False, "progress": _serialize_progress(row)}


@router.put("/preferences")
async def upsert_preferences(
    req: PreferenceSyncRequest,
    db: AsyncSession = Depends(get_db),
):
    """跨端同步用户主题与 Buddy 皮肤/免打扰开关"""
    owner_mid = await require_owner_mid(db, req.session_id)
    now = datetime.utcnow()

    res = await db.execute(
        select(UserPreference).where(UserPreference.owner_mid == owner_mid)
    )
    pref = res.scalar_one_or_none()
    if pref is None:
        pref = UserPreference(owner_mid=owner_mid, updated_at=now)
        db.add(pref)

    if req.theme_mode is not None:
        pref.theme_mode = req.theme_mode
    if req.buddy_skin is not None:
        pref.buddy_skin = req.buddy_skin
    if req.buddy_muted is not None:
        pref.buddy_muted = req.buddy_muted
    if req.buddy_minimized is not None:
        pref.buddy_minimized = req.buddy_minimized
    if req.dnd_enabled is not None:
        pref.dnd_enabled = req.dnd_enabled
    pref.updated_at = now

    await db.commit()
    return {"preferences": _serialize_pref(pref)}
