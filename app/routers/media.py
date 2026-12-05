"""
知析 ZhiXi v3.0 — 关键帧受控预览与 OBS 15 分钟签名路由 (契约 C08 / T09.3)

GET /media/frame/{segment_id}?session_id=...&redirect=false
- 强制 require_owner_mid 校验归属权，严禁跨租户遍历课程截图
- 已配置 OBS 时签发 15 分钟有效防盗链签名 URL
- 未配置 OBS 时校验路径穿越边界后返回本地受控文件流
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Segment
from app.services.huawei_obs import obs_service
from app.utils import require_owner_mid

router = APIRouter(prefix="/media", tags=["多模态受控媒体"])


@router.get("/frame/{segment_id}")
async def get_segment_frame(
    segment_id: int,
    session_id: Optional[str] = Query(None, description="会话ID"),
    redirect: bool = Query(False, description="是否 302 重定向至签名图或直接返回图片流"),
    db: AsyncSession = Depends(get_db),
):
    owner_mid = await require_owner_mid(db, session_id)
    res = await db.execute(
        select(Segment).where(
            Segment.id == segment_id,
            Segment.owner_mid == owner_mid,
        )
    )
    seg = res.scalar_one_or_none()
    if seg is None or not (seg.frame_url or "").strip():
        raise HTTPException(status_code=404, detail="关键帧不存在或无权访问")

    raw_ref = seg.frame_url.strip()
    if ".." in raw_ref or "\\" in raw_ref:
        raise HTTPException(status_code=400, detail="非法关键帧路径")

    if obs_service.is_ready:
        signed_url = obs_service.generate_presigned_url(raw_ref, expires_in=900)
        if redirect:
            return RedirectResponse(url=signed_url, status_code=302)
        return {
            "segment_id": segment_id,
            "frame_url": signed_url,
            "expires_in": 900,
            "storage": "obs",
        }

    # 本地受控目录回退
    try:
        local_file = obs_service.resolve_local_path(raw_ref)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="非法关键帧路径") from e

    if redirect:
        if not local_file.exists():
            raise HTTPException(status_code=404, detail="本地关键帧文件不存在")
        return FileResponse(path=str(local_file))

    return {
        "segment_id": segment_id,
        "frame_url": f"/media/frame/{segment_id}?session_id={session_id}&redirect=true",
        "expires_in": 900,
        "storage": "local",
    }
