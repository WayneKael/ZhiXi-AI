"""
知析 ZhiXi 共享工具函数（含强制多租户会话鉴权 T02.1）
"""
import re
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import UserSession, UserCollection

_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def normalize_name(name: Optional[str]) -> str:
    """标准化概念/节点名称（去首尾空白、折叠多空格并转小写）。"""
    if not name or not isinstance(name, str):
        return ""
    return re.sub(r"\s+", " ", name.strip()).lower()


def is_demo_session_id(session_id: Optional[str]) -> bool:
    """仅当开启演示模式且为受控演示会话 ID 时返回 True。"""
    if not getattr(settings, "demo_mode_enabled", True):
        return False
    if not session_id or not isinstance(session_id, str):
        return False
    cleaned = session_id.strip()
    if not _SESSION_ID_PATTERN.fullmatch(cleaned):
        return False
    return cleaned == "demo_session" or cleaned.startswith("demo_")


async def resolve_owner_mid(db: AsyncSession, session_id: Optional[str]) -> Optional[int]:
    """从 session_id 解析数据归属 ID (owner_mid)。

    - 受控演示会话 (demo_session / demo_*) 且演示模式开启 → 返回 0
    - 有效登录会话 (UserSession.is_valid == True) → 返回对应 bili_mid
    - 空值、格式非法、不存在或已失效 → 返回 None
    """
    if not session_id or not isinstance(session_id, str):
        return None
    cleaned = session_id.strip()
    if not cleaned or not _SESSION_ID_PATTERN.fullmatch(cleaned):
        return None
    if is_demo_session_id(cleaned):
        return 0

    result = await db.execute(
        select(UserSession.bili_mid, UserSession.is_valid).where(
            UserSession.session_id == cleaned
        )
    )
    row = result.first()
    if not row:
        return None
    bili_mid, is_valid = row[0], row[1]
    if is_valid is False or bili_mid is None:
        return None
    return int(bili_mid)


async def require_owner_mid(db: AsyncSession, session_id: Optional[str]) -> int:
    """强制解析有效 owner_mid；匿名、非法、不存在或已过期会话统一抛出 HTTP 401。"""
    owner_mid = await resolve_owner_mid(db, session_id)
    if owner_mid is None:
        raise HTTPException(
            status_code=401,
            detail="未登录或会话已失效，请重新登录",
        )
    return owner_mid


async def get_favorite_bvids(db: AsyncSession, owner_mid: Optional[int]) -> list[str]:
    """获取用户收藏视频的 bvid 列表

    用于过滤知识树、游戏、学习路径、复习等只应基于收藏视频的模块。
    """
    if owner_mid is None:
        return []
    result = await db.execute(
        select(UserCollection.bvid).where(UserCollection.owner_mid == owner_mid)
    )
    return [row[0] for row in result.fetchall()]
