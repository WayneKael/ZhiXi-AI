"""
知析 ZhiXi v3.0 — 证据级问答服务（多模态证据扩展 C03 + 三级相关性拒答路由 T11.1 / T12.1）

AI 回答时必须引用具体的 Claim + 视频时间戳，并在超纲问题上诚实拒答（grounding_status='insufficient', evidence=[]）。
"""
import json
import re
from typing import Any, Dict, List, Optional

from loguru import logger
from openai import AsyncOpenAI, OpenAI
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Claim, Concept, Segment, VideoCache, _fmt_time
from app.services.huawei_obs import obs_service
from app.services.llm_provider import get_model_name
from app.services.rag import RAGService

# ── 中文停用词（用于概念提取过滤） ──────────────────────────────
_STOPWORDS = {
    "什么", "怎么", "如何", "是否", "可以", "哪个", "哪些", "请问", "一下",
    "为什么", "有没有", "能不能", "能否", "是不是", "是什么", "多少", "哪里",
    "讲讲", "介绍", "总结", "概括", "分析", "解释", "说明", "评价", "区别",
    "内容", "视频", "知道", "告诉", "关于", "以及", "还有", "这个", "那个",
    "就是", "其实", "但是", "而且", "然后", "或者", "因为", "所以", "如果",
    "虽然", "不过", "这些", "那些", "他们", "我们", "你们", "自己", "什么样",
    "怎样", "一些", "许多", "非常", "比较", "特别", "应该", "需要", "必须",
    "当前", "课程", "根据", "提到", "步骤", "区间",
}

_EVIDENCE_SYSTEM_PROMPT = """你是知析课程证据问答助手。请严格基于以下课程视频/板书证据回答用户问题。

重要规则：
1. 每个论点句末必须标注来源角标编号，如 [1] [2]，编号严格对应下方证据列表。
2. 只引用证据中明确提到的信息，不要编造不存在的视频时间戳或讲法。
3. 若当前处于 partial_supplement 模式，请先给出原片确证部分（带 [1][2] 角标），再另起一段标注「通用学科补充：」给出延伸说明。
4. 回答自然、精准、有条理。

当前依据状态：{grounding_status}

视频证据：
{evidence_context}

用户问题：{question}"""

_INSUFFICIENT_REFUSAL = (
    "当前收藏和已编译的课程资料中未覆盖该问题，暂无可溯源的原片视频或板书证据。"
    "为避免编造不存在的课程出处，我不会强行给出带时间戳的结论；建议导入对应课程视频后再提问。"
)

GROUNDED_THRESHOLD = 0.32
PARTIAL_THRESHOLD = 0.16


def _extract_question_concepts(question: str) -> List[str]:
    """从问题中提取中文 2+ 字词与英文/数字术语，过滤停用词。"""
    concepts: List[str] = []
    for w in re.findall(r"[\u4e00-\u9fff]{2,}", question):
        if w not in _STOPWORDS and w not in concepts:
            concepts.append(w)
        if len(w) >= 5:
            for n in (4, 3, 2):
                for i in range(0, len(w) - n + 1):
                    sub = w[i:i + n]
                    if sub not in _STOPWORDS and sub not in concepts:
                        concepts.append(sub)
    for w in re.findall(r"[A-Za-z0-9_+#]{2,}", question):
        if w.lower() not in {c.lower() for c in concepts}:
            concepts.append(w)
    return concepts[:16]


def _score_evidence_relevance(question: str, item: Dict[str, Any]) -> float:
    """计算单条证据与问题的词项与字符重叠相关性得分 [0.0, 1.0]。"""
    q_terms = _extract_question_concepts(question)
    haystack = " ".join([
        str(item.get("concept") or ""),
        str(item.get("claim") or ""),
        str(item.get("text") or ""),
        str(item.get("video_title") or ""),
    ]).lower()
    if not haystack.strip():
        return 0.0

    term_hits = 0
    if q_terms:
        for t in q_terms:
            if t.lower() in haystack:
                term_hits += 1
        term_ratio = term_hits / len(q_terms)
    else:
        term_ratio = 0.0

    # 中文/英文实义字符重合兜底
    q_chars = {
        ch.lower() for ch in question
        if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", ch)
    }
    h_chars = {
        ch.lower() for ch in haystack
        if re.match(r"[\u4e00-\u9fffA-Za-z0-9]", ch)
    }
    char_ratio = (len(q_chars & h_chars) / len(q_chars)) if q_chars else 0.0

    # 词项命中权重更高，避免无关问题靠常见单字凑分
    return round(0.75 * term_ratio + 0.25 * char_ratio, 4)


def evaluate_grounding(
    question: str,
    evidence_items: List[Dict[str, Any]],
) -> tuple[str, List[Dict[str, Any]]]:
    """三级相关性边界判定 (T12.1 / C03): grounded | partial_supplement | insufficient"""
    if not evidence_items:
        return "insufficient", []

    scored: list[tuple[float, Dict[str, Any]]] = []
    for item in evidence_items:
        sc = _score_evidence_relevance(question, item)
        scored.append((sc, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = scored[0][0]

    if best_score < PARTIAL_THRESHOLD:
        return "insufficient", []

    filtered = [it for sc, it in scored if sc >= PARTIAL_THRESHOLD]
    # 重新编号 1..N 保证与正文角标 [1][2] 严格一致
    for idx, it in enumerate(filtered, start=1):
        it["ref"] = idx

    if best_score >= GROUNDED_THRESHOLD:
        return "grounded", filtered
    return "partial_supplement", filtered


def _resolve_frame_preview_url(segment_id: Optional[int], raw_frame_url: Optional[str]) -> Optional[str]:
    if not raw_frame_url or not str(raw_frame_url).strip():
        return None
    raw = str(raw_frame_url).strip()
    if raw.startswith(("http://", "https://")):
        return raw
    if obs_service.is_ready:
        try:
            return obs_service.generate_presigned_url(raw, expires_in=900)
        except Exception:
            pass
    if segment_id is not None:
        return f"/media/frame/{segment_id}"
    return None


def _build_evidence_context(
    claims: List[Dict[str, Any]],
    rag_docs: List[Any],
) -> tuple[str, List[Dict[str, Any]]]:
    """合并 Claim 证据 + 向量检索结果，生成带多模态字段的编号上下文 (T11.1 / C03)。"""
    lines: List[str] = []
    evidence_items: List[Dict[str, Any]] = []
    ref = 1

    for c in claims:
        time_label = ""
        start_time = c.get("start_time")
        end_time = c.get("end_time")
        if start_time is not None and end_time is not None:
            time_label = f"{_fmt_time(start_time)}-{_fmt_time(end_time)}"
        elif start_time is not None:
            time_label = _fmt_time(start_time)

        video_title = c.get("video_title", "")
        modality = c.get("modality_type") or "subtitle"
        header = f"[{video_title} · {modality}"
        if time_label:
            header += f" · {time_label}"
        header += "]"

        raw_text = (c.get("raw_text") or c.get("statement") or "").strip()
        lines.append(f"[{ref}] {header} \"{raw_text}\"")

        bvid_val = c.get("bvid", "")
        evidence_items.append({
            "ref": ref,
            "video_title": video_title,
            "bvid": bvid_val,
            "source_type": c.get("source_type") or "bilibili",
            "source_id": bvid_val,
            "page_cid": c.get("page_cid"),
            "modality_type": modality,
            "frame_url": _resolve_frame_preview_url(c.get("segment_id"), c.get("frame_url")),
            "time": time_label,
            "start_time": int(start_time) if start_time is not None else None,
            "end_time": int(end_time) if end_time is not None else None,
            "text": raw_text,
            "concept": c.get("concept_name", ""),
            "claim": c.get("statement", ""),
        })
        ref += 1

    existing_keys = {(ei["bvid"], ei.get("start_time")) for ei in evidence_items}

    for doc in rag_docs:
        meta = doc.metadata or {}
        bvid = meta.get("bvid", "")
        title = meta.get("title", "")
        content = (doc.page_content or "").strip()
        if not content or (bvid, None) in existing_keys:
            continue

        lines.append(f"[{ref}] [{title}] \"{content[:300]}\"")
        evidence_items.append({
            "ref": ref,
            "video_title": title,
            "bvid": bvid,
            "source_type": meta.get("source_type", "bilibili"),
            "source_id": bvid,
            "page_cid": meta.get("page_cid"),
            "modality_type": meta.get("modality_type", "subtitle"),
            "frame_url": None,
            "time": "",
            "start_time": None,
            "end_time": None,
            "text": content[:300],
            "concept": "",
            "claim": "",
        })
        ref += 1

    context = "\n\n".join(lines) if lines else "(未找到相关证据)"
    return context, evidence_items


async def _match_concepts(
    db: AsyncSession,
    keywords: List[str],
    owner_mid: int,
) -> List[Concept]:
    """根据关键词模糊匹配 Concept 表（强制按 owner_mid 隔离）。"""
    if not keywords:
        return []

    like_conds = []
    for kw in keywords:
        pattern = f"%{kw}%"
        like_conds.append(Concept.normalized_name.ilike(pattern))
        like_conds.append(Concept.name.ilike(pattern))

    stmt = (
        select(Concept)
        .where(
            Concept.owner_mid == owner_mid,
            or_(*like_conds),
        )
        .limit(20)
    )
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def _get_claims_for_concepts(
    db: AsyncSession,
    concept_ids: List[int],
    owner_mid: int,
    bvid: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """获取概念关联的所有 Claim + Segment 多模态字段（强制按 owner_mid 隔离）。"""
    if not concept_ids:
        return []

    stmt = (
        select(
            Claim,
            Concept.name.label("concept_name"),
            VideoCache.title.label("video_title"),
            VideoCache.source_type.label("video_source_type"),
            Segment.page_cid.label("seg_page_cid"),
            Segment.modality_type.label("seg_modality_type"),
            Segment.frame_url.label("seg_frame_url"),
        )
        .join(Concept, Concept.id == Claim.concept_id)
        .outerjoin(VideoCache, VideoCache.bvid == Claim.video_bvid)
        .outerjoin(Segment, Segment.id == Claim.segment_id)
        .where(
            Claim.concept_id.in_(concept_ids),
            Claim.owner_mid == owner_mid,
            Concept.owner_mid == owner_mid,
        )
    )
    if bvid:
        stmt = stmt.where(Claim.video_bvid == bvid)
    stmt = stmt.order_by(Claim.confidence.desc()).limit(30)

    result = await db.execute(stmt)
    rows = result.fetchall()

    claims = []
    for claim, concept_name, video_title, v_source_type, seg_page_cid, seg_modality, seg_frame_url in rows:
        claims.append({
            "claim_id": claim.id,
            "segment_id": claim.segment_id,
            "concept_name": concept_name or "",
            "statement": claim.statement or "",
            "claim_type": claim.claim_type or "explanation",
            "confidence": claim.confidence,
            "bvid": claim.video_bvid or "",
            "source_type": v_source_type or "bilibili",
            "page_cid": claim.page_cid if claim.page_cid is not None else seg_page_cid,
            "modality_type": seg_modality or "subtitle",
            "frame_url": seg_frame_url,
            "video_title": video_title or "",
            "start_time": claim.start_time,
            "end_time": claim.end_time,
            "raw_text": claim.raw_text or "",
        })
    return claims


def _get_llm_client() -> OpenAI:
    from app.services.llm_provider import get_llm_config
    api_key, base_url, _model = get_llm_config()
    return OpenAI(api_key=api_key, base_url=base_url)


def _get_async_llm_client() -> AsyncOpenAI:
    from app.services.llm_provider import get_llm_config
    api_key, base_url, _model = get_llm_config()
    return AsyncOpenAI(api_key=api_key, base_url=base_url)


async def _retrieve_evidence(
    db: AsyncSession,
    question: str,
    session_id: Optional[str] = None,
    bvid: Optional[str] = None,
    owner_mid: Optional[int] = None,
) -> tuple[str, List[Dict[str, Any]], int]:
    """检索证据：概念匹配 + Claim + RAG 向量补充（严格按 owner_mid 隔离）。"""
    from app.utils import require_owner_mid
    if owner_mid is None:
        owner_mid = await require_owner_mid(db, session_id)

    keywords = _extract_question_concepts(question)
    logger.info(f"[EvidenceQA] 提取关键词: {keywords}")

    concepts = await _match_concepts(db, keywords, owner_mid=owner_mid)
    concept_ids = [c.id for c in concepts]

    if bvid:
        from sqlalchemy import distinct as _distinct
        bvid_concept_ids_query = select(_distinct(Claim.concept_id)).where(
            Claim.video_bvid == bvid,
            Claim.owner_mid == owner_mid,
        )
        bvid_cids_result = await db.execute(bvid_concept_ids_query)
        bvid_cids = [row[0] for row in bvid_cids_result.all() if row[0]]
        if bvid_cids:
            bvid_concepts_result = await db.execute(
                select(Concept).where(
                    Concept.id.in_(bvid_cids),
                    Concept.owner_mid == owner_mid,
                )
            )
            bvid_concepts = bvid_concepts_result.scalars().all()
            existing_ids = set(concept_ids)
            for c in bvid_concepts:
                if c.id not in existing_ids:
                    concepts.append(c)
                    concept_ids.append(c.id)
                    existing_ids.add(c.id)

    concept_count = len(concepts)
    claims = await _get_claims_for_concepts(db, concept_ids, owner_mid=owner_mid, bvid=bvid)

    rag_docs = []
    try:
        rag = RAGService()
        rag_docs = rag.search(
            question,
            k=3,
            session_id=session_id,
            bvids=[bvid] if bvid else None,
            owner_mid=owner_mid,
        )
    except Exception as e:
        logger.warning(f"[EvidenceQA] RAG 检索失败: {e}")

    evidence_context, evidence_items = _build_evidence_context(claims, rag_docs)
    return evidence_context, evidence_items, concept_count


async def ask_with_evidence(
    db: AsyncSession,
    question: str,
    session_id: Optional[str] = None,
    bvid: Optional[str] = None,
    owner_mid: Optional[int] = None,
) -> Dict[str, Any]:
    """证据级问答 — 非流式版本（含三级相关性拒答路由 T12.1）。"""
    _raw_ctx, raw_items, concept_count = await _retrieve_evidence(
        db, question, session_id, bvid=bvid, owner_mid=owner_mid
    )
    grounding_status, filtered_items = evaluate_grounding(question, raw_items)

    # 超纲短路拒答：不调 LLM 瞎编，固定返回 evidence=[]
    if grounding_status == "insufficient":
        return {
            "answer": _INSUFFICIENT_REFUSAL,
            "evidence": [],
            "concept_count": 0,
            "grounding_status": "insufficient",
        }

    evidence_context = "\n\n".join(
        f"[{it['ref']}] [{it['video_title']} · {it.get('modality_type', 'subtitle')} · {it['time']}] \"{it['text']}\""
        for it in filtered_items
    )
    system_content = _EVIDENCE_SYSTEM_PROMPT.format(
        grounding_status=grounding_status,
        evidence_context=evidence_context,
        question=question,
    )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]

    client = _get_llm_client()
    response = client.chat.completions.create(
        model=get_model_name(),
        messages=messages,
        temperature=0.4,
    )
    answer = response.choices[0].message.content or ""

    return {
        "answer": answer,
        "evidence": filtered_items,
        "concept_count": concept_count,
        "grounding_status": grounding_status,
    }


async def ask_with_evidence_stream(
    db: AsyncSession,
    question: str,
    session_id: Optional[str] = None,
    bvid: Optional[str] = None,
    owner_mid: Optional[int] = None,
):
    """证据级问答 — SSE 流式版本（含三级相关性拒答路由与多模态 [[EVIDENCE_JSON]]）。"""
    _raw_ctx, raw_items, concept_count = await _retrieve_evidence(
        db, question, session_id, bvid=bvid, owner_mid=owner_mid
    )
    grounding_status, filtered_items = evaluate_grounding(question, raw_items)

    if grounding_status == "insufficient":
        def refuse_generate():
            yield _INSUFFICIENT_REFUSAL
            payload = {
                "evidence": [],
                "concept_count": 0,
                "grounding_status": "insufficient",
            }
            yield f"\n[[EVIDENCE_JSON]]{json.dumps(payload, ensure_ascii=False)}"
        return refuse_generate()

    evidence_context = "\n\n".join(
        f"[{it['ref']}] [{it['video_title']} · {it.get('modality_type', 'subtitle')} · {it['time']}] \"{it['text']}\""
        for it in filtered_items
    )
    system_content = _EVIDENCE_SYSTEM_PROMPT.format(
        grounding_status=grounding_status,
        evidence_context=evidence_context,
        question=question,
    )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]
    client = _get_llm_client()

    def generate():
        stream = client.chat.completions.create(
            model=get_model_name(),
            messages=messages,
            temperature=0.4,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

        evidence_payload = {
            "evidence": filtered_items,
            "concept_count": concept_count,
            "grounding_status": grounding_status,
        }
        yield f"\n[[EVIDENCE_JSON]]{json.dumps(evidence_payload, ensure_ascii=False)}"

    return generate()
