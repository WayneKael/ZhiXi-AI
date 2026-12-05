"""
BiliMind 知识树学习导航系统
知识游戏路由 - 概念辨析题
"""
import random
import re
import uuid
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from app.database import get_db, get_db_context
from app.models import (
    Claim,
    Concept,
    GameScore,
    KnowledgeEdge,
    KnowledgeNode,
    NodeSegmentLink,
    QuestionAttempt,
    Segment,
    UserCollection,
    _fmt_time,
)
from app.services.buddy_protocol import buddy_manager
from app.services.graph_store import GraphStore
from app.services.srs import record_review_basic
from app.services.state_store import state_store
from app.services.tree_builder import _is_noise_name
from app.utils import require_owner_mid
from app.config import settings

router = APIRouter(prefix="/game", tags=["知识游戏"])

CHALLENGE_TTL_SECONDS = 7200
RECENT_DEDUP_TTL_SECONDS = 86400


def _challenge_store_key(challenge_id: str) -> str:
    return f"zhixi:challenge:{challenge_id}"


def _challenge_meta_key(challenge_id: str) -> str:
    return f"zhixi:challenge_meta:{challenge_id}"


def _recent_store_key(owner_mid: int) -> str:
    return f"zhixi:game:recent:{owner_mid}"


_VARIANT_TEMPLATES = [
    ("positive_definition", lambda name: f"以下哪一项最准确地描述了「{name}」的核心定义？"),
    ("reverse_discrimination", lambda name: f"关于「{name}」的关键特征与适用边界，下列哪项表述与课程讲解一致？"),
    ("concept_application", lambda name: f"在课程实践与例题推导中，以下哪项准确体现了「{name}」的作用？"),
]


async def _find_remediation_context(
    db: AsyncSession,
    owner_mid: int,
    node_id: int,
    node_name: str,
) -> tuple[Optional[str], Optional[dict]]:
    """查找目标考点的前置概念名与最佳原片补学 Segment (T13.2 / T14.1)"""
    prereq_name: Optional[str] = None
    remediation_segment: Optional[dict] = None

    if node_id > 0:
        edge_res = await db.execute(
            select(KnowledgeEdge, KnowledgeNode.name)
            .join(KnowledgeNode, KnowledgeNode.id == KnowledgeEdge.source_node_id)
            .where(
                KnowledgeEdge.target_node_id == node_id,
                KnowledgeEdge.owner_mid == owner_mid,
                KnowledgeEdge.relation_type.in_(("prerequisite", "prerequisite_of")),
                (KnowledgeEdge.review_status.is_(None)) | (KnowledgeEdge.review_status != "rejected"),
            )
            .limit(1)
        )
        edge_row = edge_res.first()
        if edge_row:
            prereq_name = edge_row[1]

        seg_res = await db.execute(
            select(Segment)
            .join(NodeSegmentLink, NodeSegmentLink.segment_id == Segment.id)
            .where(
                NodeSegmentLink.node_id == node_id,
                NodeSegmentLink.owner_mid == owner_mid,
                Segment.owner_mid == owner_mid,
            )
            .order_by(Segment.start_time.asc())
            .limit(1)
        )
        seg = seg_res.scalar_one_or_none()
        if seg is not None:
            st = int(seg.start_time) if seg.start_time is not None else 0
            et = int(seg.end_time) if seg.end_time is not None else st + 30
            remediation_segment = {
                "segment_id": seg.id,
                "bvid": seg.video_bvid,
                "source_id": seg.video_bvid,
                "page_cid": seg.page_cid,
                "start_time": st,
                "end_time": min(et, st + 30) if et > st else st + 30,
                "time_label": f"{_fmt_time(st)}-{_fmt_time(min(et, st + 30) if et > st else st + 30)}",
                "text": (seg.cleaned_text or seg.raw_text or "")[:300],
            }

    if remediation_segment is None and node_name:
        cl_res = await db.execute(
            select(Claim)
            .join(Concept, Concept.id == Claim.concept_id)
            .where(
                Claim.owner_mid == owner_mid,
                Concept.owner_mid == owner_mid,
                Concept.name == node_name,
            )
            .order_by(Claim.confidence.desc())
            .limit(1)
        )
        cl = cl_res.scalar_one_or_none()
        if cl is not None:
            st = int(cl.start_time) if cl.start_time is not None else 0
            et = int(cl.end_time) if cl.end_time is not None else st + 30
            remediation_segment = {
                "segment_id": cl.segment_id,
                "bvid": cl.video_bvid or "",
                "source_id": cl.video_bvid or "",
                "page_cid": cl.page_cid,
                "start_time": st,
                "end_time": min(et, st + 30) if et > st else st + 30,
                "time_label": f"{_fmt_time(st)}-{_fmt_time(min(et, st + 30) if et > st else st + 30)}",
                "text": (cl.raw_text or cl.statement or "")[:300],
            }

    return prereq_name, remediation_segment


def _compute_srs_quality(is_correct: bool, hint_level_used: int) -> int:
    """T14.2: 按所用最高启发提示层数折算 SM-2 隐式复习评分 (5/4/3/1)"""
    if not is_correct:
        return 1
    if hint_level_used <= 0:
        return 5
    if hint_level_used == 1:
        return 4
    return 3


BAD_NAME_FRAGMENTS = {
    "为什么", "怎么", "然后", "这个", "那个", "这里", "那里", "我们", "你们",
    "其实", "就是", "所以", "但是", "因为", "而这", "总", "大家", "东西",
    "我", "你", "他", "她", "它", "咱", "玩", "不做", "告别", "回城", "会涨",
    "教授", "老师", "讲师", "导师", "博主", "UP主", "up主", "作者", "专家",
    "清华", "北大", "同学", "朋友", "观众", "粉丝",
}

BAD_EXACT_NAMES = {
    "hello", "thank", "thanks", "never", "maybe", "can", "like", "yeah", "ok",
    "okay", "咱们", "玩的", "大家", "同学们", "朋友们",
}


BAD_PHRASE_NAMES = {
    "\u65e0\u8bba", "\u4ec5\u4ec5", "\u6240\u6709\u7684\u6587\u660e\u5e76\u4e0d",
    "\u7528\u4e00\u4e2a\u5b57\u6982\u62ec\u5c31",
    "\u53e6\u5916\u4e00\u95e8", "\u54ce\u8fd9\u771f", "\u5c82\u4e0d",
    "\u770b\u8d77\u6765\u5c31\u50cf", "\u8fd9\u4e0d\u5c31", "\u4e5f\u4e0d\u80fd\u8bf4",
    "\u5e76\u4e0d", "\u90a3\u5c31", "\u52fe\u80a1\u5b9a\u7406\u5f88\u6709\u610f\u601d",
    "\u7cfb\u7edf\u5b66\u4e60", "\u4e0a\u8bc1",
}


QUIZ_BAD_NAME_RE = re.compile(
    r"^(而|这|那|就|也|并|不|很|只|仅|无论|如果|因为|所以|但是|然后|其实|可能|可以|不是|没有|大家|我们|你|我|他|她|它|咱|哎)"
)

QUIZ_GOOD_NAME_RE = re.compile(
    r"(算法|密码|加密|解密|模型|函数|变量|数组|循环|语句|系统|协议|框架|"
    r"矩阵|概率|统计|几何|三角|平方|斜边|直角|分区|显卡|CUDA|GPU|"
    r"PPT|AI|Python|PHP|MACD|ROT13|BrainFuck|Ook|Studio|Visual|"
    r"设计|结构|工艺|模式|管理|能力|方法|概念|基础|知识|技术|操作)"
)


QUIZ_TOPIC_BUCKETS = [
    ("ctf_crypto", re.compile(r"(密码|加密|解密|ROT13|BrainFuck|Ook|Polybius|摩斯|培根|仿射|栅栏)")),
    ("programming", re.compile(r"(Python|PHP|函数|变量|数组|循环|语句|代码|脚本|Visual|Studio|快捷键)")),
    ("math", re.compile(r"(数学|几何|三角|斜边|直角|平方|矩阵|概率|统计|建模|勾股)")),
    ("ai", re.compile(r"(AI|机器学习|模型|算法|智能|SIRI|Apple Intelligence)")),
    ("office", re.compile(r"(PPT|幻灯片|字体|动画|保存|视图|图片压缩)")),
    ("system", re.compile(r"(Windows|CUDA|GPU|显卡|磁盘|分区|系统|U盘|BIOS|UEFI)")),
    ("design", re.compile(r"(设计|结构|工艺|交互|屏幕|玻璃|灵动岛|实时活动)")),
    ("driving", re.compile(r"(汽车|档位|D档|N档|驻车|驾驶|车库)")),
    ("exam", re.compile(r"(真题|样题|考试|竞赛|保送|论文|科研|综测)")),
    ("food", re.compile(r"(锅巴|糍粑|火锅|刺梨|辣椒|折耳根|脆哨|小吃)")),
]


def _quiz_topic_key(data: dict) -> str:
    main_topic_id = data.get("main_topic_id")
    if main_topic_id:
        return f"topic:{main_topic_id}"
    name = str(data.get("name") or "")
    for key, pattern in QUIZ_TOPIC_BUCKETS:
        if pattern.search(name):
            return key
    return "general"


# T29.3: 近期出题去重统一迁入 state_store，消除模块级可变全局字典
async def _choose_quiz_node(nodes: list[tuple[int, dict]], owner_mid: int) -> tuple[int, dict]:
    state = await state_store.get_json(_recent_store_key(owner_mid)) or {
        "topics": [],
        "nodes": [],
        "names": [],
    }
    recent_nodes = set(state.get("nodes") or [])
    fresh_nodes = [(nid, data) for nid, data in nodes if nid not in recent_nodes]
    if len(fresh_nodes) >= 4:
        nodes = fresh_nodes
    recent_names = set(state.get("names") or [])
    fresh_names = [(nid, data) for nid, data in nodes if str(data.get("name") or "").strip() not in recent_names]
    if len(fresh_names) >= 4:
        nodes = fresh_names

    buckets: dict[str, list[tuple[int, dict]]] = {}
    for nid, data in nodes:
        buckets.setdefault(_quiz_topic_key(data), []).append((nid, data))

    recent_topics = list(state.get("topics") or [])
    recent_topic_set = set(recent_topics[-3:])
    available_keys = [key for key in buckets if key not in recent_topic_set] or list(buckets.keys())
    topic_key = random.choice(available_keys)
    chosen = random.choice(buckets[topic_key])

    topics_updated = (recent_topics + [topic_key])[-5:]
    nodes_updated = (list(state.get("nodes") or []) + [chosen[0]])[-80:]
    names_updated = (list(state.get("names") or []) + [str(chosen[1].get("name") or "").strip()])[-30:]
    await state_store.set_json(
        _recent_store_key(owner_mid),
        {"topics": topics_updated, "nodes": nodes_updated, "names": names_updated},
        ttl_seconds=RECENT_DEDUP_TTL_SECONDS,
    )
    return chosen


def _is_good_quiz_node(data: dict, strict: bool = True) -> bool:
    name = str(data.get("name") or "").strip()
    definition = str(data.get("definition") or "").strip()
    confidence = float(data.get("confidence") or 0.0)
    source_count = int(data.get("source_count") or 0)
    if not name or not definition:
        return False
    if confidence and confidence < 0.55:
        return False
    if strict and source_count > 0 and source_count <= 1 and confidence < 0.72:
        return False
    if _is_noise_name(name):
        return False
    if QUIZ_BAD_NAME_RE.search(name):
        return False
    if name.lower() in BAD_EXACT_NAMES:
        return False
    if name in BAD_PHRASE_NAMES:
        return False
    if re.match(r"^\d+\s+", name):
        return False
    if re.fullmatch(r"[A-Za-z]{2,8}", name) and not re.fullmatch(r"[A-Z0-9]{2,6}", name):
        return False
    if len(name) < 2 or len(name) > 28:
        return False
    if any(fragment in name for fragment in BAD_NAME_FRAGMENTS):
        return False
    if name.endswith(("的", "了", "呢", "吧", "吗")):
        return False
    if re.search(r"[，。！？；：,.!?;:]$", name):
        return False
    if len(definition) < 8 or definition == name:
        return False
    if any(fragment in definition for fragment in ("莫名其妙", "不知道", "无意义", "中涉及的关键概念")):
        return False
    if strict and "\u5728\u89c6\u9891\u300a" in definition and "\u88ab\u63d0\u53ca\u7684\u6982\u5ff5" in definition:
        return False
    if strict and "\u89c6\u9891\u4e2d\u8ba8\u8bba" in definition and source_count <= 1:
        return False
    if strict and not QUIZ_GOOD_NAME_RE.search(name) and source_count <= 1 and confidence < 0.65:
        return False
    return True


def _is_good_quiz_claim(concept_name: str, statement: str, confidence: float) -> bool:
    name = (concept_name or "").strip()
    text = (statement or "").strip()
    if not name or not text:
        return False
    if confidence and confidence < 0.55:
        return False
    if not _is_good_quiz_node({"name": name, "definition": text, "confidence": max(confidence, 0.7), "source_count": 2}, strict=False):
        return False
    if len(text) < 12 or len(text) > 180:
        return False
    if text.startswith(("这个", "那个", "然后", "所以", "但是", "因为", "我们", "你们", "大家")):
        return False
    return True


async def _load_claim_quiz_nodes(db: AsyncSession, session_id: str, owner_mid: Optional[int]) -> list[tuple[int, dict]]:
    stmt = (
        select(Claim, Concept)
        .join(Concept, Concept.id == Claim.concept_id)
        .where(Claim.statement != None)
    )
    if owner_mid is not None:
        stmt = stmt.where(Claim.owner_mid == owner_mid, Concept.owner_mid == owner_mid)
    elif session_id:
        stmt = stmt.where(Claim.session_id == session_id)
    stmt = stmt.order_by(Claim.confidence.desc()).limit(500)

    result = await db.execute(stmt)
    nodes: list[tuple[int, dict]] = []
    seen: set[tuple[str, str]] = set()
    per_video_count: dict[str, int] = {}
    for claim, concept in result.all():
        video_key = claim.video_bvid or "unknown"
        if per_video_count.get(video_key, 0) >= 8:
            continue
        concept_name = (concept.name or "").strip()
        statement = (claim.statement or "").strip()
        confidence = float(claim.confidence or 0.0)
        if not _is_good_quiz_claim(concept_name, statement, confidence):
            continue
        key = (concept_name, statement)
        if key in seen:
            continue
        seen.add(key)
        per_video_count[video_key] = per_video_count.get(video_key, 0) + 1
        nodes.append((
            -claim.id,
            {
                "node_type": "concept",
                "name": concept_name,
                "definition": statement,
                "difficulty": concept.difficulty or 1,
                "main_topic_id": f"video:{claim.video_bvid}" if claim.video_bvid else concept.video_bvid,
                "confidence": max(confidence, 0.7),
                "source_count": max(concept.source_count or 1, 2),
            },
        ))
    return nodes


TITLE_PATTERNS = [
    (r"勾股定理", "勾股定理", "直角三角形中两条直角边平方和等于斜边平方的基本几何定理。"),
    (r"二部图.*匹配|匹配", "二部图匹配", "在二部图中选择互不共享端点的边，用于描述配对、分配等离散数学问题。"),
    (r"DeepSeek", "DeepSeek", "一类大语言模型工具，可用于问答、写作、编程辅助和知识处理。"),
    (r"双系统|Ubuntu|Win11|NVIDIA|GPU", "双系统安装", "在同一台电脑上安装 Windows 与 Linux 等两个操作系统，并处理启动、分区和驱动配置。"),
    (r"Visual Studio|快捷键", "Visual Studio 快捷键", "在 Visual Studio 中通过组合键快速执行编辑、导航、调试等操作以提升开发效率。"),
    (r"CTF|古典密码|密码学", "古典密码", "密码学早期的一类加密方法，包括凯撒密码、替换密码、栅栏密码等。"),
    (r"AI算法|系统学习AI|低效学习", "系统学习 AI 算法", "围绕人工智能算法建立结构化学习路径，避免只追热点而缺少体系。"),
]


def _title_quiz_items(title: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for pattern, name, definition in TITLE_PATTERNS:
        if re.search(pattern, title, re.IGNORECASE):
            items.append((name, definition))
    return items


async def _load_video_title_quiz_nodes(db: AsyncSession, session_id: str, owner_mid: Optional[int]) -> list[tuple[int, dict]]:
    stmt = select(UserCollection.bvid, UserCollection.title)
    if owner_mid is not None:
        stmt = stmt.where(UserCollection.owner_mid == owner_mid)
    else:
        stmt = stmt.where(UserCollection.session_id == session_id)
    result = await db.execute(stmt)

    nodes: list[tuple[int, dict]] = []
    seen: set[str] = set()
    for index, (bvid, title) in enumerate(result.all(), start=1):
        for name, definition in _title_quiz_items(title or ""):
            if name in seen:
                continue
            seen.add(name)
            nodes.append((
                -1000000 - index * 10 - len(nodes),
                {
                    "node_type": "concept",
                    "name": name,
                    "definition": definition,
                    "difficulty": 1,
                    "main_topic_id": f"video:{bvid}",
                    "confidence": 0.82,
                    "source_count": 2,
                },
            ))
    return nodes


async def _get_session_graph(db: AsyncSession, session_id: Optional[str]) -> GraphStore:
    from app.utils import resolve_owner_mid as _resolve_owner_mid
    owner_mid = await _resolve_owner_mid(db, session_id)
    graph = GraphStore(graph_path=settings.graph_persist_path)
    # 知识对战只基于收藏视频
    await graph.load_from_db(db, owner_mid=owner_mid, session_id=session_id)
    return graph


async def _get_quiz_nodes(db: AsyncSession, session_id: str, owner_mid: int) -> list[tuple[int, dict]]:
    graph = GraphStore(graph_path=settings.graph_persist_path)
    await graph.load_from_db(db, owner_mid=owner_mid, session_id=session_id)

    nodes = [
        (nid, data) for nid, data in graph.graph.nodes(data=True)
        if data.get("node_type") in ("concept",) and _is_good_quiz_node(data)
    ]
    if len(nodes) < 8:
        nodes = [
            (nid, data) for nid, data in graph.graph.nodes(data=True)
            if data.get("node_type") in ("concept",) and _is_good_quiz_node(data, strict=False)
        ]

    claim_nodes = await _load_claim_quiz_nodes(db, session_id, owner_mid)
    title_nodes = await _load_video_title_quiz_nodes(db, session_id, owner_mid)
    merged = title_nodes + nodes + claim_nodes
    deduped: list[tuple[int, dict]] = []
    seen: set[tuple[str, str]] = set()
    for nid, data in merged:
        key = (str(data.get("name") or "").strip(), str(data.get("definition") or "").strip())
        if key in seen:
            continue
        seen.add(key)
        deduped.append((nid, data))
    return deduped


class AnswerRequest(BaseModel):
    session_id: str
    challenge_id: Optional[str] = None
    node_a_id: Optional[int] = None
    node_b_id: Optional[int] = None
    answer: str
    duration_ms: Optional[int] = None


class HintRequest(BaseModel):
    session_id: str
    challenge_id: str
    level: int


@router.get("/challenge")
async def get_challenge(
    session_id: Optional[str] = Query(None, description="会话ID"),
    target_node_id: Optional[int] = Query(None, description="可选：指定考点节点ID（同考点变式重测 T16.2）"),
    exclude_challenge_id: Optional[str] = Query(None, description="可选：排除上一题ID以切换题型"),
    db: AsyncSession = Depends(get_db),
):
    """概念辨析题（防泄题 C04 + 同考点变式排重 T16.2：绝不含 correct_option 与 node_a.definition）"""
    owner_mid = await require_owner_mid(db, session_id)
    assert session_id is not None

    nodes = await _get_quiz_nodes(db, session_id, owner_mid=owner_mid)

    if len(nodes) < 3:
        return {"empty": True, "message": "知识图谱中有定义的概念不足（需要至少3个）", "options": []}

    prev_variant_idx: Optional[int] = None
    if exclude_challenge_id:
        prev_meta = await state_store.get_json(_challenge_meta_key(exclude_challenge_id))
        if prev_meta and int(prev_meta.get("owner_mid", -1)) == owner_mid:
            prev_variant_idx = int(prev_meta.get("variant_index", 0))

    if target_node_id is not None:
        matched = [(nid, data) for nid, data in nodes if nid == target_node_id]
        if not matched:
            raise HTTPException(status_code=404, detail="指定考点不存在或无权访问")
        target_id, target_data = matched[0]
    else:
        target_id, target_data = await _choose_quiz_node(nodes, owner_mid=owner_mid)

    target_name = str(target_data.get("name", "")).strip()
    correct_def = str(target_data.get("definition", "")).strip()

    others = [
        (nid, data) for nid, data in nodes
        if nid != target_id
        and str(data.get("definition", "")).strip() != correct_def
    ]
    random.shuffle(others)

    distractors = []
    seen_defs = {correct_def}
    for nid, data in others:
        d = str(data.get("definition", "")).strip()
        if d and d not in seen_defs:
            distractors.append(d)
            seen_defs.add(d)
        if len(distractors) >= 3:
            break

    if len(distractors) < 3:
        return {"empty": True, "message": "可用的干扰定义不足", "options": []}

    all_defs = [correct_def] + distractors[:3]
    random.shuffle(all_defs)
    correct_label = ""
    option_labels = {}
    for i, d in enumerate(all_defs):
        label = chr(65 + i)
        option_labels[label] = d
        if d == correct_def:
            correct_label = label

    # 若携带 exclude_challenge_id，则强制切换不同变式题干 (T16.2)
    variant_index = 0 if prev_variant_idx is None else (prev_variant_idx + 1) % len(_VARIANT_TEMPLATES)
    variant_type, stem_builder = _VARIANT_TEMPLATES[variant_index]
    stem = stem_builder(target_name)

    prereq_name, remediation_segment = await _find_remediation_context(
        db=db, owner_mid=owner_mid, node_id=target_id, node_name=target_name
    )

    wrong_labels = [lbl for lbl in sorted(option_labels.keys()) if lbl != correct_label]
    error_cycle = (
        ["prerequisite_gap", "concept_confusion", "boundary_omission"]
        if prereq_name
        else ["concept_confusion", "boundary_omission", "prerequisite_gap"]
    )
    distractor_map = {lbl: error_cycle[idx % len(error_cycle)] for idx, lbl in enumerate(wrong_labels)}

    challenge_id = uuid.uuid4().hex
    challenge_state = {
        "challenge_id": challenge_id,
        "owner_mid": owner_mid,
        "session_id": session_id,
        "node_id": target_id,
        "node_name": target_name,
        "correct_option": correct_label,
        "correct_definition": correct_def,
        "options": option_labels,
        "stem": stem,
        "variant_index": variant_index,
        "variant_type": variant_type,
        "hint_max_level": 0,
        "distractor_map": distractor_map,
        "linked_prerequisite_name": prereq_name,
        "remediation_segment": remediation_segment,
        "created_at": datetime.utcnow().isoformat(),
    }
    await state_store.set_json(
        _challenge_store_key(challenge_id),
        challenge_state,
        ttl_seconds=CHALLENGE_TTL_SECONDS,
    )
    await state_store.set_json(
        _challenge_meta_key(challenge_id),
        {"owner_mid": owner_mid, "node_id": target_id, "variant_index": variant_index, "stem": stem},
        ttl_seconds=CHALLENGE_TTL_SECONDS,
    )

    return {
        "challenge_id": challenge_id,
        "stem": stem,
        "variant_type": variant_type,
        "node_a": {"id": target_id, "name": target_name, "type": "concept"},
        "node_b": {"id": 0, "name": "", "type": ""},
        "options": sorted(option_labels.keys()),
        "option_labels": option_labels,
        "mode": "definition",
    }


@router.post("/hint")
async def request_hint(req: HintRequest, db: AsyncSession = Depends(get_db)):
    """苏格拉底式三层渐进启发提示接口 (契约 C05 / T14.1)

    强制按 L1 -> L2 -> L3 顺序解锁；L1 绝不泄露正确选项字母或标准答案原文。
    """
    owner_mid = await require_owner_mid(db, req.session_id)
    if req.level not in (1, 2, 3):
        raise HTTPException(status_code=422, detail="level 必须为 1、2 或 3")

    challenge = await state_store.get_json(_challenge_store_key(req.challenge_id))
    if not challenge or int(challenge.get("owner_mid", -1)) != owner_mid:
        raise HTTPException(status_code=404, detail="题目不存在、已过期或无权访问")

    current_max = int(challenge.get("hint_max_level", 0))
    if req.level > current_max + 1:
        raise HTTPException(
            status_code=400,
            detail=f"请先按序解锁第 {current_max + 1} 层启发提示，不可跳过直接查看 L{req.level}",
        )

    node_name = str(challenge.get("node_name") or "该概念")
    prereq_name = challenge.get("linked_prerequisite_name")
    remediation_seg = challenge.get("remediation_segment")
    correct_opt = str(challenge.get("correct_option") or "")
    options: dict = challenge.get("options") or {}

    if req.level == 1:
        hint_text = (
            f"先停下来想一想：「{node_name}」在课程里最核心要解决什么问题，它的成立前提或适用边界是什么？"
            "把四个选项里明显张冠李戴的描述先划掉试试。"
        )
        linked_node = None
        linked_seg = None
    elif req.level == 2:
        if prereq_name:
            hint_text = f"提示线索：理解「{node_name}」需要先回顾前置概念「{prereq_name}」。"
            linked_node = prereq_name
        else:
            hint_text = f"提示线索：回到课程讲解「{node_name}」的核心原片时间窗，留意老师强调的关键条件。"
            linked_node = node_name
        if remediation_seg:
            hint_text += f" 可参考原片时间窗 {remediation_seg.get('time_label', '')}。"
        linked_seg = remediation_seg
    else:
        wrong_keys = [k for k in sorted(options.keys()) if k != correct_opt]
        excluded = "、".join(wrong_keys[:2]) if wrong_keys else "干扰项"
        hint_text = (
            f"排除推导拆解：选项 {excluded} 描述的是其他概念或遗漏了关键约束条件，"
            f"请把注意力聚焦在剩下的选项中与「{node_name}」定义最直接对应的那一项。"
        )
        linked_node = prereq_name or node_name
        linked_seg = remediation_seg

    new_max = max(current_max, req.level)
    challenge["hint_max_level"] = new_max
    await state_store.set_json(
        _challenge_store_key(req.challenge_id),
        challenge,
        ttl_seconds=CHALLENGE_TTL_SECONDS,
    )

    return {
        "challenge_id": req.challenge_id,
        "level": req.level,
        "hint_text": hint_text,
        "linked_node_name": linked_node,
        "linked_segment": linked_seg,
        "max_level_used": new_max,
    }


@router.post("/answer")
async def submit_answer(req: AnswerRequest, db: AsyncSession = Depends(get_db)):
    """提交答案（服务端判题 C06 + QuestionAttempt 错因落库 T13.2 + 提示折算 SRS T14.2）"""
    owner_mid = await require_owner_mid(db, req.session_id)
    if not req.challenge_id:
        raise HTTPException(status_code=400, detail="缺少 challenge_id，请刷新题目后重试")

    challenge = await state_store.pop_json(_challenge_store_key(req.challenge_id))
    if not challenge:
        raise HTTPException(status_code=404, detail="题目已过期或已提交，请获取新题")
    if int(challenge.get("owner_mid", -1)) != owner_mid:
        await state_store.set_json(
            _challenge_store_key(req.challenge_id),
            challenge,
            ttl_seconds=CHALLENGE_TTL_SECONDS,
        )
        raise HTTPException(status_code=404, detail="题目不存在或无权访问")

    correct_label = str(challenge.get("correct_option", "")).strip().upper()
    correct_def = str(challenge.get("correct_definition", "")).strip()
    submitted = (req.answer or "").strip().upper()
    is_correct = bool(correct_label) and submitted == correct_label
    hint_level_used = int(challenge.get("hint_max_level", 0))
    srs_quality = _compute_srs_quality(is_correct, hint_level_used)

    error_type: Optional[str] = None
    if not is_correct:
        if req.duration_ms is not None and req.duration_ms < 1500:
            error_type = "careless"
        else:
            dmap = challenge.get("distractor_map") or {}
            error_type = dmap.get(submitted, "concept_confusion")

    remediation_segment = challenge.get("remediation_segment")
    remediation_seg_id = (
        remediation_segment.get("segment_id") if isinstance(remediation_segment, dict) else None
    )
    node_id_val = int(challenge.get("node_id") or 0)

    # T13.2: 写入 QuestionAttempt 逐题作答流水表
    attempt = QuestionAttempt(
        owner_mid=owner_mid,
        session_id=req.session_id,
        challenge_id=req.challenge_id,
        node_id=node_id_val,
        question_stem=str(challenge.get("stem") or ""),
        options_json=challenge.get("options") or {},
        selected_option=submitted,
        correct_option=correct_label,
        is_correct=is_correct,
        duration_ms=req.duration_ms,
        hint_level_used=hint_level_used,
        error_type=error_type,
        remediation_segment_id=remediation_seg_id,
        user_calibrated=False,
    )
    db.add(attempt)

    score = 0
    streak = 0
    score_delta = 0
    try:
        result = await db.execute(select(GameScore).where(GameScore.session_id == req.session_id))
        gs = result.scalars().first()
        if not gs:
            gs = GameScore(session_id=req.session_id)
            db.add(gs)
            await db.flush()
        gs.total_challenges += 1
        gs.correct_count += 1 if is_correct else 0
        if is_correct:
            gs.streak += 1
            gs.best_streak = max(gs.best_streak, gs.streak)
            score_delta = 10 + gs.streak * 2
            gs.score += score_delta
        else:
            gs.streak = 0
        score = gs.score
        streak = gs.streak
        await db.commit()
    except Exception:
        await db.rollback()

    # T14.2: 按提示折算后的 srs_quality 自动更新 SRS 复习间隔
    srs_updated = False
    if node_id_val > 0:
        try:
            await record_review_basic(db, req.session_id, node_id_val, srs_quality)
            srs_updated = True
        except Exception as srs_err:
            logger.warning(f"Game answer implicit SRS update skipped: {srs_err}")

        # T30.2: 知识对战判分完成后自动事件驱动增量刷新记忆节点与掌握度
        try:
            from app.services.memory.consolidation import sync_user_memory_delta
            await sync_user_memory_delta(
                db=db,
                owner_mid=owner_mid,
                affected_node_ids=[node_id_val],
                session_id=req.session_id,
                event_type="game_answer",
                quality=srs_quality,
            )
        except Exception as sync_err:
            logger.warning(f"Game answer incremental memory sync skipped: {sync_err}")

    if is_correct:
        try:
            await buddy_manager.emit_event(
                owner_mid=owner_mid,
                event="REMEDIATION_PASSED",
                speech_text=f"太棒了！「{challenge.get('node_name', '')}」已通过检验，复习计划已推进。",
                action_payload={"node_id": node_id_val, "srs_quality": srs_quality},
            )
        except Exception:
            pass

    return {
        "challenge_id": req.challenge_id,
        "is_correct": is_correct,
        "correct": is_correct,
        "correct_option": correct_label,
        "correct_answer": correct_def,
        "correct_answer_label": correct_label,
        "explanation": correct_def,
        "score_delta": score_delta,
        "score": score,
        "streak": streak,
        "hint_level_used": hint_level_used,
        "srs_quality": srs_quality,
        "srs_updated": srs_updated,
        "error_type": error_type,
        "remediation_segment": remediation_segment,
    }


@router.get("/stats")
async def get_stats(session_id: Optional[str] = Query(None), db: AsyncSession = Depends(get_db)):
    await require_owner_mid(db, session_id)
    assert session_id is not None
    result = await db.execute(select(GameScore).where(GameScore.session_id == session_id))
    gs = result.scalars().first()
    if not gs:
        return {"total": 0, "correct": 0, "streak": 0, "best_streak": 0, "score": 0}
    return {
        "total": gs.total_challenges,
        "correct": gs.correct_count,
        "streak": gs.streak,
        "best_streak": gs.best_streak,
        "score": gs.score,
    }
