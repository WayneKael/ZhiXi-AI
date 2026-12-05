"""
知析 ZhiXi v3.0 — 华为小艺开放平台「云 A2A」智能体“小映”核心技能服务 (T26.1 / T26.2)

统一封装 6 项核心生态技能，对接知析数据库中的概念、带时间戳证据、学习路径、
待复习队列与跨端学习断点，并按 owner_mid 严格隔离。
"""
from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Optional

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    Claim,
    Concept,
    KnowledgeNode,
    LearningProgress,
    SRSRecord,
    VideoCache,
    _fmt_time,
)

AGENT_CARD: dict[str, Any] = {
    "name": "小映",
    "display_name": "知析 ZhiXi · 小映知识智能体",
    "protocol": "huawei-celia-cloud-a2a",
    "version": "1.0.0",
    "description": "个人视频知识导航与证据溯源智能体：支持概念检索、视频秒数证据定位、待复习计划与学习断点同步。",
    "endpoints": {
        "init": "/harmony-agent/cloud-a2a/init",
        "chat": "/harmony-agent/cloud-a2a/chat",
        "clear_context": "/harmony-agent/cloud-a2a/clear-context",
        "terminate": "/harmony-agent/cloud-a2a/terminate",
    },
}

AGENT_SKILLS: list[dict[str, str]] = [
    {"id": "KnowledgeSearchSkill", "name": "知识检索", "description": "检索个人课程知识图谱中的核心概念与定义"},
    {"id": "EvidenceTraceSkill", "name": "证据溯源", "description": "定位知识点在课程原视频中的精确时间区间与原话"},
    {"id": "ConceptExplainSkill", "name": "概念解释", "description": "结合已编译课程论断解释概念并附带出处"},
    {"id": "LearningPathSkill", "name": "学习路径", "description": "按前置依赖推荐课程知识点学习顺序"},
    {"id": "ReviewPlanSkill", "name": "复习规划", "description": "查询今日到期 SRS 待复习知识点清单"},
    {"id": "ProgressSyncSkill", "name": "断点续学", "description": "查询最近多平台课程播放断点实现跨端续播"},
]


_INTENT_SPLIT_RE = re.compile(
    r"(?:帮我|请问|请|查一下|查询|找一下|看看|告诉我|解释一下|解释|介绍一下|总结一下|总结|"
    r"在视频里|在视频中|在视频|在课程里|在课程|哪一秒|哪个时间|什么时候|哪里讲的|讲的|讲解|"
    r"是什么|什么意思|怎么理解|为什么|的证据|的原话|的出处|知识点|概念|证据|视频|课程|一下|呢|吗|吧|的|在)"
)


def _extract_terms(text: str) -> list[str]:
    cleaned = _INTENT_SPLIT_RE.sub(" ", text or "")
    terms: list[str] = []
    for raw_tok in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_+#]{2,}", cleaned):
        tok = raw_tok.strip()
        if tok and tok not in terms:
            terms.append(tok)
        # 若中文片段较长，补充 2-4 字滑窗片段提升口语问句召回
        if re.fullmatch(r"[\u4e00-\u9fff]{5,}", tok):
            for n in (4, 3, 2):
                for i in range(0, len(tok) - n + 1):
                    sub = tok[i:i + n]
                    if sub not in terms:
                        terms.append(sub)
    return terms[:12]


async def execute_celia_skill(
    db: AsyncSession,
    query: str,
    owner_mid: int,
    session_id: str = "demo_session",
) -> dict[str, Any]:
    """根据小艺传入的自然语言指令路由并执行对应知析技能。"""
    q = (query or "").strip()
    now = datetime.utcnow()

    # 1) 待复习清单查询
    if any(k in q for k in ("复习", "待复习", "背诵", "SRS", "计划")):
        res = await db.execute(
            select(SRSRecord, KnowledgeNode)
            .join(KnowledgeNode, KnowledgeNode.id == SRSRecord.node_id)
            .where(
                KnowledgeNode.owner_mid == owner_mid,
                SRSRecord.next_review_date <= now,
            )
            .order_by(SRSRecord.next_review_date.asc())
            .limit(8)
        )
        rows = res.all()
        if not rows:
            # 若尚无到期记录，返回当前用户核心概念作为推荐复习项
            fallback_res = await db.execute(
                select(KnowledgeNode)
                .where(KnowledgeNode.owner_mid == owner_mid, KnowledgeNode.review_status != "rejected")
                .order_by(KnowledgeNode.source_count.desc())
                .limit(5)
            )
            nodes = fallback_res.scalars().all()
            if not nodes:
                return {
                    "skill_used": "ReviewPlanSkill",
                    "reply": "当前知识库暂无待复习知识点，你可以先在知析导入并编译课程视频。",
                    "citations": [],
                    "artifacts": [{"type": "review_list", "items": []}],
                }
            items = [{"node_id": n.id, "name": n.name, "definition": n.definition or ""} for n in nodes]
            summary = "、".join(it["name"] for it in items)
            return {
                "skill_used": "ReviewPlanSkill",
                "reply": f"今天暂无超期复习项，推荐巩固以下 {len(items)} 个核心知识点：{summary}。",
                "citations": [],
                "artifacts": [{"type": "review_list", "items": items}],
            }

        items = [
            {
                "node_id": kn.id,
                "name": kn.name,
                "definition": kn.definition or "",
                "interval_days": rec.interval_days,
            }
            for rec, kn in rows
        ]
        summary = "、".join(it["name"] for it in items)
        return {
            "skill_used": "ReviewPlanSkill",
            "reply": f"今天共有 {len(items)} 个待复习知识点：{summary}。你可以在知析复习中心逐一巩固。",
            "citations": [],
            "artifacts": [{"type": "review_list", "items": items}],
        }

    # 2) 最近学习断点查询
    if any(k in q for k in ("断点", "看到哪", "进度", "续播", "上次学")):
        prog_res = await db.execute(
            select(LearningProgress)
            .where(LearningProgress.owner_mid == owner_mid)
            .order_by(LearningProgress.updated_at.desc())
            .limit(5)
        )
        progs = prog_res.scalars().all()
        if not progs:
            return {
                "skill_used": "ProgressSyncSkill",
                "reply": "暂未记录到跨端播放断点，打开任意课程视频观看后将自动同步进度。",
                "citations": [],
                "artifacts": [{"type": "progress_list", "items": []}],
            }
        items = [
            {
                "source_type": p.source_type,
                "source_id": p.source_id,
                "page_cid": p.page_cid,
                "position_label": _fmt_time(p.last_position_sec),
                "last_position_sec": p.last_position_sec,
                "progress_pct": p.progress_pct,
            }
            for p in progs
        ]
        top = items[0]
        return {
            "skill_used": "ProgressSyncSkill",
            "reply": f"你最近学习到 {top['source_id']} 的 {top['position_label']}（进度 {top['progress_pct']:.0f}%），可直接点击续播。",
            "citations": [],
            "artifacts": [{"type": "progress_list", "items": items}],
        }

    # 3) 概念检索与原片时间戳证据溯源
    terms = _extract_terms(q)
    claim_stmt = (
        select(Claim, Concept.name, VideoCache.title)
        .join(Concept, Concept.id == Claim.concept_id)
        .outerjoin(VideoCache, VideoCache.bvid == Claim.video_bvid)
        .where(Claim.owner_mid == owner_mid, Concept.owner_mid == owner_mid)
    )
    if terms:
        conds = []
        for t in terms:
            pat = f"%{t}%"
            conds.append(Concept.name.ilike(pat))
            conds.append(Claim.statement.ilike(pat))
            conds.append(Claim.raw_text.ilike(pat))
        claim_stmt = claim_stmt.where(or_(*conds))
    claim_res = await db.execute(claim_stmt.order_by(Claim.confidence.desc()).limit(5))
    claim_rows = claim_res.all()

    citations: list[dict[str, Any]] = []
    if claim_rows:
        reply_lines = []
        for idx, (cl, cname, vtitle) in enumerate(claim_rows, start=1):
            t_label = _fmt_time(cl.start_time) if cl.start_time is not None else "00:00"
            citations.append({
                "ref": idx,
                "concept": cname,
                "bvid": cl.video_bvid or "",
                "video_title": vtitle or cl.video_bvid or "",
                "start_time": int(cl.start_time) if cl.start_time is not None else 0,
                "end_time": int(cl.end_time) if cl.end_time is not None else None,
                "time_label": t_label,
                "statement": cl.statement,
            })
            reply_lines.append(f"[{idx}]「{cname}」：{cl.statement}（出处：《{vtitle or cl.video_bvid}》 {t_label}）")
        return {
            "skill_used": "EvidenceTraceSkill",
            "reply": "\n".join(reply_lines),
            "citations": citations,
            "artifacts": [{"type": "evidence_citations", "items": citations}],
        }

    # 兜底查 KnowledgeNode
    kn_stmt = select(KnowledgeNode).where(
        KnowledgeNode.owner_mid == owner_mid,
        KnowledgeNode.review_status != "rejected",
    )
    if terms:
        kn_conds = [KnowledgeNode.name.ilike(f"%{t}%") | KnowledgeNode.definition.ilike(f"%{t}%") for t in terms]
        kn_stmt = kn_stmt.where(or_(*kn_conds))
    kn_res = await db.execute(kn_stmt.order_by(KnowledgeNode.source_count.desc()).limit(5))
    kns = kn_res.scalars().all()
    if kns:
        lines = [f"- {n.name}：{n.definition or '已收录核心概念'}" for n in kns]
        return {
            "skill_used": "KnowledgeSearchSkill",
            "reply": "在你的知析知识库中找到以下相关概念：\n" + "\n".join(lines),
            "citations": [],
            "artifacts": [
                {"type": "knowledge_nodes", "items": [{"id": n.id, "name": n.name, "definition": n.definition or ""} for n in kns]}
            ],
        }

    return {
        "skill_used": "EvidenceTraceSkill",
        "reply": "当前个人知识库中暂未检索到与该问题直接对应的课程原片证据，建议导入相关课程视频后重试。",
        "citations": [],
        "artifacts": [],
    }
