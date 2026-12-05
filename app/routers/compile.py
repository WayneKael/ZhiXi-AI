"""
知映 ZhiYing — 知识编译路由

提供视频知识编译的 API 端点：
- POST /compile/video  — 启动编译（后台任务）
- GET  /compile/status/{task_id} — 查询编译进度
- GET  /compile/result/{bvid}  — 获取编译结果
"""
import uuid
import asyncio
import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, BackgroundTasks, Depends
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, get_db_context
from app.models import (
    Concept, Claim, ConceptRelation, Segment, VideoCache, CompileJob,
)
from app.config import settings
from app.services.knowledge_compiler import compile_video, _fmt_time, CompileAbortError
from app.services.bilibili import BilibiliService
from app.services.content_fetcher import ContentFetcher
from app.services.asr import ASRService
from app.services.state_store import state_store
from app.utils import resolve_owner_mid as _resolve_owner_mid, require_owner_mid
from app.routers.auth import get_session

router = APIRouter(prefix="/compile", tags=["知识编译"])


# ==================== 辅助函数 ====================

def _classify_from_video_info(video_info: dict) -> Optional[str]:
    """从 B站 API video_info 判断内容类型"""
    if not video_info:
        return None
    pages = video_info.get("pages") or []
    duration = video_info.get("duration", 0)
    # 多P视频 → course（需要展开分集编译）
    if len(pages) > 1:
        return "course"
    if duration and duration < 120:
        return "short_video"
    if duration and duration > settings.max_compile_duration:
        return "course"
    return "single_video"


def _extract_season_key(video_info: dict) -> Optional[str]:
    """从 video_info 提取合集/系列标识"""
    if not video_info:
        return None
    ugc_season = video_info.get("ugc_season")
    if ugc_season:
        return str(ugc_season.get("id") or ugc_season.get("season_id") or "")
    pages = video_info.get("pages") or []
    if len(pages) > 1:
        return f"multi_p_{video_info.get('aid', '')}"
    return None


def _extract_season_name(video_info: dict) -> Optional[str]:
    """从 video_info 提取合集/系列名称"""
    if not video_info:
        return None
    ugc_season = video_info.get("ugc_season")
    if ugc_season:
        return ugc_season.get("title") or ugc_season.get("name") or "合集视频"
    pages = video_info.get("pages") or []
    if len(pages) > 1:
        return video_info.get("title", "多P视频")
    return None


# ==================== 任务状态存储（StateStore + CompileJob 双写持久化 T29.3） ====================

COMPILE_STATE_TTL_SECONDS = 86400
compile_task_lock = asyncio.Lock()


def _compile_store_key(task_id: str) -> str:
    return f"zhixi:compile:{task_id}"


async def _save_compile_job(
    task_id: str,
    owner_mid: int,
    session_id: str,
    source_id: str,
    status: str,
    stage: str,
    progress: float,
    message: str,
    error_code: Optional[str] = None,
    page_cid: Optional[int] = None,
    source_type: str = "bilibili",
    db: Optional[AsyncSession] = None,
) -> dict:
    payload = {
        "task_id": task_id,
        "owner_mid": owner_mid,
        "session_id": session_id,
        "source_type": source_type,
        "source_id": source_id,
        "bvid": source_id,
        "page_cid": page_cid,
        "status": status,
        "stage": stage,
        "progress": progress,
        "message": message,
        "error_code": error_code,
    }
    await state_store.set_json(
        _compile_store_key(task_id),
        payload,
        ttl_seconds=COMPILE_STATE_TTL_SECONDS,
    )

    async def _upsert(session: AsyncSession) -> None:
        res = await session.execute(select(CompileJob).where(CompileJob.task_id == task_id))
        job = res.scalar_one_or_none()
        if job is None:
            job = CompileJob(
                task_id=task_id,
                owner_mid=owner_mid,
                session_id=session_id,
                source_type=source_type,
                source_id=source_id,
                page_cid=page_cid,
                status=status,
                stage=stage,
                progress=progress,
                message=message,
                error_code=error_code,
            )
            session.add(job)
        else:
            job.status = status
            job.stage = stage
            job.progress = progress
            job.message = message
            job.error_code = error_code
        await session.commit()

    if db is not None:
        await _upsert(db)
    else:
        async with get_db_context() as session:
            await _upsert(session)

    # T19.1: 同步广播 COMPILE_PROGRESS 学伴事件 (C11)
    try:
        from app.services.buddy_protocol import buddy_manager
        await buddy_manager.emit_event(
            owner_mid=owner_mid,
            event="COMPILE_PROGRESS",
            speech_text=message,
            action_payload={
                "task_id": task_id,
                "bvid": source_id,
                "stage": stage,
                "status": status,
                "progress": progress,
                "error_code": error_code,
            },
        )
    except Exception:
        pass
    return payload


async def _load_compile_job(
    task_id: str,
    owner_mid: int,
    db: Optional[AsyncSession] = None,
) -> Optional[dict]:
    cached = await state_store.get_json(_compile_store_key(task_id))
    if cached is not None:
        if int(cached.get("owner_mid", -1)) != owner_mid:
            return None
        return cached

    async def _fetch(session: AsyncSession) -> Optional[dict]:
        res = await session.execute(
            select(CompileJob).where(
                CompileJob.task_id == task_id,
                CompileJob.owner_mid == owner_mid,
            )
        )
        job = res.scalar_one_or_none()
        if job is None:
            return None
        return {
            "task_id": job.task_id,
            "owner_mid": job.owner_mid,
            "session_id": job.session_id,
            "source_type": job.source_type,
            "source_id": job.source_id,
            "bvid": job.source_id,
            "page_cid": job.page_cid,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
            "message": job.message,
            "error_code": job.error_code,
        }

    if db is not None:
        return await _fetch(db)
    async with get_db_context() as session:
        return await _fetch(session)


# ==================== 请求/响应模型 ====================

class CompileRequest(BaseModel):
    """编译请求"""
    bvid: str
    session_id: str
    cid: Optional[int] = None  # 可选，指定分P进行单集编译
    page_title: Optional[str] = None  # 可选，分集标题


class CompileTaskResponse(BaseModel):
    """编译任务响应"""
    task_id: str
    message: str


class CompileStatusResponse(BaseModel):
    """编译状态响应 (含 C02 stage 与 T06.3 error_code)"""
    status: str  # running / completed / failed
    stage: str = "queued"
    progress: float
    message: str
    error_code: Optional[str] = None


# ==================== GET /compile/pages/{bvid} ====================

@router.get("/pages/{bvid}")
async def get_video_pages(
    bvid: str,
    session_id: str = Query(..., description="会话ID"),
):
    """
    获取多P视频的分集列表，用于展开课程目录
    """
    session = await get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="未登录或会话已过期")
    cookies = session.get("cookies", {})
    user_info = session.get("user_info", {})
    mid = int(user_info.get("mid") or cookies.get("DedeUserID") or 0)

    # 演示用户：使用无cookie的公开API获取视频分页信息
    if mid == 0:
        bili = BilibiliService()
    else:
        bili = BilibiliService(
            sessdata=cookies.get("SESSDATA"),
            bili_jct=cookies.get("bili_jct"),
            dedeuserid=cookies.get("DedeUserID"),
        )
    try:
        video_info = await bili.get_video_info(bvid)
        if not video_info:
            raise HTTPException(status_code=404, detail="视频不存在")
        pages = video_info.get("pages") or []
        result_pages = []
        for p in pages:
            result_pages.append({
                "cid": p.get("cid"),
                "page": p.get("page"),
                "part": p.get("part", f"第{p.get('page', '?')}集"),
                "duration": p.get("duration", 0),
            })
        return {
            "bvid": bvid,
            "title": video_info.get("title", ""),
            "total_duration": video_info.get("duration", 0),
            "pages_count": len(pages),
            "pages": result_pages,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取分集列表失败 [{bvid}]: {e}")
        raise HTTPException(status_code=500, detail=f"获取分集失败: {e}")
    finally:
        await bili.close()


# ==================== POST /compile/video ====================

@router.post("/video", response_model=CompileTaskResponse)
async def compile_video_endpoint(
    request: CompileRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    启动视频知识编译（后台任务，强制会话鉴权）

    将视频字幕编译为 Concept-Claim-Evidence 三级知识结构
    """
    owner_mid = await require_owner_mid(db, request.session_id)
    task_id = str(uuid.uuid4())

    await _save_compile_job(
        task_id=task_id,
        owner_mid=owner_mid,
        session_id=request.session_id,
        source_id=request.bvid,
        status="running",
        stage="queued",
        progress=0.0,
        message="编译初始化中...",
        error_code=None,
        page_cid=request.cid,
        db=db,
    )

    background_tasks.add_task(
        _compile_video_task,
        task_id,
        request.bvid,
        request.session_id,
        request.cid,
        request.page_title,
        owner_mid,
    )

    return CompileTaskResponse(task_id=task_id, message="编译已开始")


async def _compile_video_task(
    task_id: str,
    bvid: str,
    session_id: str,
    page_cid: Optional[int] = None,
    page_title: Optional[str] = None,
    owner_mid: Optional[int] = None,
):
    """后台编译任务。page_cid 可选，用于分集编译"""
    resolved_owner_mid = owner_mid
    try:
        if resolved_owner_mid is None:
            async with get_db_context() as tmp_db:
                resolved_owner_mid = await _resolve_owner_mid(tmp_db, session_id)
        if resolved_owner_mid is None:
            resolved_owner_mid = 0

        is_single_page = bool(page_cid)
        await _save_compile_job(
            task_id=task_id,
            owner_mid=resolved_owner_mid,
            session_id=session_id,
            source_id=bvid,
            status="running",
            stage="fetching_subtitle",
            progress=0.1,
            message="正在获取视频内容...",
            page_cid=page_cid,
        )

        session = await get_session(session_id)
        cookies = (session or {}).get("cookies", {})

        bili = BilibiliService(
            sessdata=cookies.get("SESSDATA"),
            bili_jct=cookies.get("bili_jct"),
            dedeuserid=cookies.get("DedeUserID"),
        )
        asr_service = ASRService()
        content_fetcher = ContentFetcher(bili, asr_service)

        try:
            if compile_task_lock.locked():
                await _save_compile_job(
                    task_id=task_id,
                    owner_mid=resolved_owner_mid,
                    session_id=session_id,
                    source_id=bvid,
                    status="running",
                    stage="queued",
                    progress=0.05,
                    message="已有视频正在编译，正在排队...",
                    page_cid=page_cid,
                )

            async with compile_task_lock:
                await _save_compile_job(
                    task_id=task_id,
                    owner_mid=resolved_owner_mid,
                    session_id=session_id,
                    source_id=bvid,
                    status="running",
                    stage="extracting_graph",
                    progress=0.2,
                    message="正在编译知识结构...",
                    page_cid=page_cid,
                )

                sync_video_title = page_title or bvid
                sync_owner_mid = resolved_owner_mid

                async with get_db_context() as db:
                    vc_result = await db.execute(
                        select(VideoCache).where(VideoCache.bvid == bvid)
                    )
                    video_cache = vc_result.scalars().first()

                    if not video_cache or not video_cache.duration:
                        try:
                            video_info = await bili.get_video_info(bvid)
                            if video_info:
                                duration = video_info.get("duration") or 0
                                if not video_cache:
                                    video_cache = VideoCache(
                                        bvid=bvid,
                                        cid=video_info.get("cid"),
                                        title=video_info.get("title", "未知标题"),
                                        description=video_info.get("desc", ""),
                                        owner_name=(video_info.get("owner") or {}).get("name", ""),
                                        owner_mid=(video_info.get("owner") or {}).get("mid"),
                                        duration=duration,
                                        pic_url=video_info.get("pic", ""),
                                        source_type="bilibili",
                                        source_url=f"https://www.bilibili.com/video/{bvid}",
                                        content_source="unknown",
                                        is_processed=False,
                                        extraction_status="pending",
                                        session_id=session_id,
                                        data_owner_mid=sync_owner_mid,
                                        content_category=_classify_from_video_info(video_info),
                                        series_key=_extract_season_key(video_info),
                                        series_name=_extract_season_name(video_info),
                                    )
                                    db.add(video_cache)
                                    await db.flush()
                                    await db.commit()
                                    logger.info(f"[{bvid}] 预创建 VideoCache: duration={duration}s, category={video_cache.content_category}")
                                elif not video_cache.duration:
                                    video_cache.duration = duration
                                    video_cache.content_category = video_cache.content_category or _classify_from_video_info(video_info)
                                    video_cache.series_key = video_cache.series_key or _extract_season_key(video_info)
                                    await db.flush()
                                    await db.commit()
                        except Exception as e:
                            logger.warning(f"[{bvid}] 获取视频信息失败(预检查): {e}")

                    if not is_single_page:
                        if video_cache and video_cache.duration and video_cache.duration > settings.max_compile_duration:
                            hours = video_cache.duration / 3600
                            hint = ""
                            if video_cache.content_category == "course":
                                hint = "这是多集课程合集，请点击左侧展开箭头，选择单集编译。"
                            elif hours > 24:
                                hint = "疑似多集课程合集，请检查确认。"
                            await _save_compile_job(
                                task_id=task_id,
                                owner_mid=sync_owner_mid,
                                session_id=session_id,
                                source_id=bvid,
                                status="failed",
                                stage="failed",
                                progress=0.0,
                                message=(
                                    f"❌ 视频时长 {hours:.1f} 小时，超过编译上限 {settings.max_compile_duration / 3600:.0f} 小时。 "
                                    + hint
                                ),
                                error_code="DURATION_EXCEEDED",
                                page_cid=page_cid,
                                db=db,
                            )
                            logger.warning(f"[{bvid}] 编译被拒绝: 时长 {hours:.1f}h > 上限 {settings.max_compile_duration / 3600:.0f}h")
                            return

                    sync_video_title = (video_cache.title if video_cache and video_cache.title else (page_title or bvid))
                    result = await compile_video(
                        db=db,
                        bvid=bvid,
                        session_id=session_id,
                        content_fetcher=content_fetcher,
                        owner_mid=sync_owner_mid,
                        page_cid=page_cid,
                        page_title=page_title,
                    )

                await _save_compile_job(
                    task_id=task_id,
                    owner_mid=sync_owner_mid,
                    session_id=session_id,
                    source_id=bvid,
                    status="completed",
                    stage="completed",
                    progress=1.0,
                    message=(
                        f"编译完成: {result['concept_count']} 个概念, "
                        f"{result['claim_count']} 个论断, "
                        f"{result['peak_count']} 个知识峰值"
                    ),
                    error_code=None,
                    page_cid=page_cid,
                )
                logger.info(f"[{bvid}] 编译任务完成: {result}")

                if result.get("concept_count", 0) > 0:
                    try:
                        from app.routers.collection import _sync_video_to_tree
                        from app.models import NodeSegmentLink
                        from app.services.memory.consolidation import sync_user_memory_delta
                        async with get_db_context() as sync_db:
                            sync_result = await _sync_video_to_tree(
                                sync_db, bvid, sync_video_title, sync_owner_mid, session_id
                            )
                            await sync_db.commit()
                            # T30.2: 视频编译落库后自动事件驱动增量刷新记忆图谱
                            link_rows = await sync_db.execute(
                                select(NodeSegmentLink.node_id)
                                .where(
                                    NodeSegmentLink.video_bvid == bvid,
                                    NodeSegmentLink.owner_mid == sync_owner_mid,
                                )
                                .distinct()
                            )
                            affected_ids = [r[0] for r in link_rows.fetchall() if r[0]]
                            if affected_ids:
                                await sync_user_memory_delta(
                                    db=sync_db,
                                    owner_mid=sync_owner_mid,
                                    affected_node_ids=affected_ids,
                                    session_id=session_id,
                                    event_type="compile",
                                )
                        logger.info(f"[{bvid}] 自动同步知识树并触发记忆增量同步: {sync_result}")
                    except Exception as sync_err:
                        logger.warning(f"[{bvid}] 自动同步知识树/记忆失败: {sync_err}")

        finally:
            await bili.close()

    except CompileAbortError as e:
        logger.warning(f"编译严格中止 [{bvid}] code={e.error_code}: {e.message}")
        await _save_compile_job(
            task_id=task_id,
            owner_mid=resolved_owner_mid or 0,
            session_id=session_id,
            source_id=bvid,
            status="failed",
            stage="failed",
            progress=0.0,
            message=e.message,
            error_code=e.error_code,
            page_cid=page_cid,
        )

    except Exception as e:
        error_msg = str(e)
        if "database is locked" in error_msg:
            error_msg = "数据库繁忙，请稍后重试（并发编译过多）"
        logger.error(f"编译任务失败 [{bvid}]: {e}")
        await _save_compile_job(
            task_id=task_id,
            owner_mid=resolved_owner_mid or 0,
            session_id=session_id,
            source_id=bvid,
            status="failed",
            stage="failed",
            progress=0.0,
            message=f"编译失败: {error_msg}",
            error_code="COMPILE_ERROR",
            page_cid=page_cid,
        )


# ==================== GET /compile/status/{task_id} ====================

@router.get("/status/{task_id}", response_model=CompileStatusResponse)
async def get_compile_status(
    task_id: str,
    session_id: str = Query(..., description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """查询编译任务状态（优先 StateStore，重启后自动回源 CompileJob 持久化表）"""
    owner_mid = await require_owner_mid(db, session_id)
    task = await _load_compile_job(task_id, owner_mid=owner_mid, db=db)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    return CompileStatusResponse(
        status=task["status"],
        stage=task.get("stage", task["status"]),
        progress=task["progress"],
        message=task["message"],
        error_code=task.get("error_code"),
    )


# ==================== GET /compile/status/{task_id}/stream (SSE) ====================

@router.get("/status/{task_id}/stream")
async def stream_compile_status(
    task_id: str,
    session_id: str = Query(..., description="会话ID"),
    db: AsyncSession = Depends(get_db),
):
    """通过 SSE 实时推送编译进度（替代轮询）"""
    owner_mid = await require_owner_mid(db, session_id)
    task = await _load_compile_job(task_id, owner_mid=owner_mid, db=db)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    async def event_stream():
        last_key = None
        while True:
            cur = await _load_compile_job(task_id, owner_mid=owner_mid)
            if not cur:
                break
            cur_key = (cur.get("status"), cur.get("stage"), cur.get("progress"), cur.get("error_code"))
            if cur_key != last_key:
                last_key = cur_key
                yield f"data: {json.dumps({'status': cur['status'], 'stage': cur.get('stage', cur['status']), 'progress': cur.get('progress', 0), 'message': cur['message'], 'error_code': cur.get('error_code')}, ensure_ascii=False)}\n\n"
            if cur["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(1.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ==================== GET /compile/result/{bvid} ====================

@router.get("/result/{bvid}")
async def get_compile_result(
    bvid: str,
    session_id: Optional[str] = Query(None, description="会话ID"),
    page_cid: Optional[int] = Query(None, description="分P cid，用于分集结果过滤"),
    db: AsyncSession = Depends(get_db),
):
    """
    获取视频的完整编译结果

    返回 Concept-Claim-Evidence 结构 + 时间轴密度 + 前置关系
    page_cid 可选，用于分集编译时只返回该分集的结果
    """
    owner_mid = await require_owner_mid(db, session_id)
    is_page = bool(page_cid)

    # 获取视频元信息（VideoCache 按 bvid 共享，不可误用 UP 主 owner_mid 过滤）
    vc_result = await db.execute(select(VideoCache).where(VideoCache.bvid == bvid))
    video_cache = vc_result.scalars().first()

    # 校验当前用户是否已编译该视频或拥有该视频记录
    has_user_seg = await db.scalar(
        select(func.count()).select_from(Segment).where(
            Segment.video_bvid == bvid,
            Segment.owner_mid == owner_mid,
        )
    )
    has_user_claim = await db.scalar(
        select(func.count()).select_from(Claim).where(
            Claim.video_bvid == bvid,
            Claim.owner_mid == owner_mid,
        )
    )
    if not video_cache or (
        not has_user_seg
        and not has_user_claim
        and video_cache.data_owner_mid != owner_mid
    ):
        raise HTTPException(status_code=404, detail="视频未编译，请先编译")

    video_title = video_cache.title or "未知标题"
    video_duration = video_cache.duration

    # 获取当前用户的 Concepts（严格按 owner_mid 隔离）
    concept_rows = await db.execute(select(Concept).where(Concept.owner_mid == owner_mid))
    all_concepts = concept_rows.scalars().all()

    # 获取当前用户此视频关联的 Claims（按 page_cid 过滤）
    claim_query = select(Claim).where(
        Claim.video_bvid == bvid,
        Claim.owner_mid == owner_mid,
    )
    if is_page:
        claim_query = claim_query.where(Claim.page_cid == page_cid)
        claim_rows = await db.execute(claim_query)
        all_claims = claim_rows.scalars().all()
    else:
        claim_rows = await db.execute(claim_query)
        all_claims = claim_rows.scalars().all()

    # 建立 concept_id -> claims 映射
    concept_id_to_claims: dict[int, list] = {}
    relevant_concept_ids = set()
    for cl in all_claims:
        relevant_concept_ids.add(cl.concept_id)
        concept_id_to_claims.setdefault(cl.concept_id, []).append(cl)

    # 只返回与此视频相关的概念
    relevant_concepts = [c for c in all_concepts if c.id in relevant_concept_ids]

    # 构建 concepts 响应
    concepts_response = []
    for concept in relevant_concepts:
        claims_list = concept_id_to_claims.get(concept.id, [])
        claims_response = []
        for cl in claims_list:
            time_label = ""
            if cl.start_time is not None and cl.end_time is not None:
                time_label = f"{_fmt_time(cl.start_time)}-{_fmt_time(cl.end_time)}"
            claims_response.append({
                "id": cl.id,
                "statement": cl.statement,
                "type": cl.claim_type,
                "confidence": cl.confidence,
                "time": time_label,
                "start_time": cl.start_time,
                "end_time": cl.end_time,
                "raw_text": cl.raw_text or "",
            })

        concepts_response.append({
            "id": concept.id,
            "name": concept.name,
            "definition": concept.definition or "",
            "difficulty": concept.difficulty,
            "source_count": concept.source_count,
            "claims": claims_response,
        })

    # 获取 Segments（按 page_cid 过滤）
    seg_query = select(Segment).where(Segment.video_bvid == bvid)
    if is_page:
        seg_query = seg_query.where(Segment.page_cid == page_cid)
    if owner_mid is not None:
        seg_query = seg_query.where(Segment.owner_mid == owner_mid)
    seg_rows = await db.execute(seg_query.order_by(Segment.segment_index))
    segments = seg_rows.scalars().all()

    # 构建 timeline
    timeline = []
    for seg in segments:
        # 查找该片段时间范围内的概念
        seg_concept_names = []
        for cl in all_claims:
            if cl.start_time is not None and cl.end_time is not None:
                if seg.start_time is not None and seg.end_time is not None:
                    if cl.start_time < seg.end_time and cl.end_time > seg.start_time:
                        # 找到概念名
                        for c in relevant_concepts:
                            if c.id == cl.concept_id and c.name not in seg_concept_names:
                                seg_concept_names.append(c.name)

        entry = {
            "start": seg.start_time,
            "end": seg.end_time,
            "density": seg.knowledge_density or 0.0,
            "is_peak": seg.is_peak or False,
            "modality_type": seg.modality_type or seg.source_type or "subtitle",
            "frame_url": seg.frame_url,
        }
        if seg_concept_names:
            entry["concepts"] = seg_concept_names
        timeline.append(entry)

    # 获取 ConceptRelations（只返回当前视频相关的前置关系）
    rel_query = select(ConceptRelation)
    if owner_mid is not None:
        rel_query = rel_query.where(ConceptRelation.owner_mid == owner_mid)
    rel_rows = await db.execute(rel_query)
    all_relations = rel_rows.scalars().all()

    # 构建 prerequisites 响应（只包含与当前视频相关的概念）
    concept_id_to_name = {c.id: c.name for c in relevant_concepts}
    # 也包含 prerequisite 概念（可能不在 relevant_concepts 中）
    all_concept_id_to_name = {c.id: c.name for c in all_concepts}

    prerequisites_response = []
    for rel in all_relations:
        src_name = all_concept_id_to_name.get(rel.source_concept_id)
        tgt_name = all_concept_id_to_name.get(rel.target_concept_id)
        if src_name and tgt_name:
            # 至少一端是当前视频的概念
            if rel.source_concept_id in relevant_concept_ids or rel.target_concept_id in relevant_concept_ids:
                prerequisites_response.append({
                    "source": src_name,
                    "target": tgt_name,
                    "type": rel.relation_type,
                })

    # 统计
    peak_count = sum(1 for seg in segments if seg.is_peak)

    return {
        "video": {
            "bvid": bvid,
            "title": video_title,
            "duration": video_duration,
        },
        "concepts": concepts_response,
        "timeline": timeline,
        "prerequisites": prerequisites_response,
        "stats": {
            "concept_count": len(relevant_concepts),
            "claim_count": len(all_claims),
            "peak_count": peak_count,
        },
    }
