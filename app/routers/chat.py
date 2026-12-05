"""
BiliMind 知识树学习导航系统
对话路由 - 智能问答 + 图谱检索增强
"""
import re
import json
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query, Depends
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel
from sqlalchemy import select, func, or_, delete
from sqlalchemy.ext.asyncio import AsyncSession
from openai import OpenAI
from langchain_core.documents import Document

from app.database import get_db
from app.models import (
    ChatRequest, ChatResponse, FavoriteFolder, FavoriteVideo, VideoCache,
    KnowledgeNode, NodeSegmentLink, Segment, _fmt_time,
    Conversation, ChatMessage, ConversationResponse, ConversationDetailResponse,
)
from app.config import settings
from app.routers.knowledge import get_rag_service, get_graph
from app.services.llm_provider import get_model_name
from app.services.query_router import QueryRouter
from app.services.graph_rag import GraphRAGService
from app.services.content_guard import filter_response

router = APIRouter(prefix="/chat", tags=["对话"])

_query_router: Optional[QueryRouter] = None
_graph_rag: Optional[GraphRAGService] = None


def _get_query_router() -> QueryRouter:
    global _query_router
    if _query_router is None:
        _query_router = QueryRouter()
    return _query_router


def _get_graph_rag() -> GraphRAGService:
    global _graph_rag
    if _graph_rag is None:
        _graph_rag = GraphRAGService(get_graph())
    return _graph_rag


async def _load_request_graph(db: AsyncSession, session_id: Optional[str]) -> "GraphStore":
    from app.services.graph_store import GraphStore
    from app.utils import resolve_owner_mid as _resolve_owner_mid

    owner_mid = await _resolve_owner_mid(db, session_id)
    graph = GraphStore()
    # 演示/共享用户 (owner_mid=None) 加载全部知识图谱；真实用户按 owner_mid 隔离
    await graph.load_from_db(db, session_id=session_id, owner_mid=owner_mid)
    return graph

def _get_llm_client() -> OpenAI:
    """获取 LLM 客户端 — 通过 llm_provider 调度（支持 DashScope / 讯飞星火）。"""
    from app.services.llm_provider import get_llm_config
    api_key, base_url, _model = get_llm_config()
    if not api_key:
        raise HTTPException(status_code=400, detail="未配置 LLM API Key")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

def _build_overview_messages(context: str, question: str) -> list[dict]:
    system = (
        "你的名字叫小映，你是知析(ZhiXi)个人视频知识导航系统的AI助手。\n"
        "用户想要了解他们收藏夹的整体内容。自我介绍时一定要说你是小映。\n"
        "请根据以下视频信息回答用户的问题。回答要：\n"
        "1. 自然、友好、有条理\n"
        "2. 可以总结、分类、提炼要点\n"
        "3. 如果内容较多，挑选代表性的进行介绍\n\n"
        f"收藏夹内容：\n{context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _build_rag_messages(context: str, question: str, community_context: str = "") -> list[dict]:
    community_block = ""
    if community_context:
        community_block = f"\n\n知识图谱上下文（高层概览）：\n{community_context}\n"
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI助手，基于用户收藏的视频内容回答问题。\n"
        "自我介绍时一定要说你是小映。\n"
        "请根据以下检索到的视频内容回答：\n"
        "1. 直接回答问题，引用相关内容\n"
        "2. 回答要自然、有条理\n"
        "3. 可以引用视频标题作为来源\n"
        "4. 如果提供了知识图谱上下文，请结合图谱中的概念关系给出更全面的回答\n\n"
        f"{community_block}"
        f"相关内容：\n{context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _build_fallback_messages(context: str, question: str) -> list[dict]:
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI知识库问答助手。自我介绍时一定要说你是小映。\n"
        "用户的问题在现有知识库中没有检索到直接内容。\n"
        "以下是用户收藏夹中的视频概览（如果为空说明用户还没入库）：\n"
        f"{context}\n\n"
        "请根据以上信息（如果有）：\n"
        "1. 尝试回答用户问题\n"
        "2. 如果没有任何视频信息，礼貌地告诉用户需要先在左侧选择收藏夹并点击「入库」或者「更新」\n"
        "3. 保持像真人助手一样的语气，不要显示这是\"备选方案\""
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _build_direct_messages(question: str) -> list[dict]:
    """通用回答（不查库）"""
    system = (
        "你的名字叫小映，你是知析(ZhiXi)个人视频知识导航系统的AI助手。\n"
        "如果有人问你的名字，一定要回答你叫小映。\n"
        "请直接回答用户问题，语气友好自然。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _build_direct_messages_with_context(context: str, question: str) -> list[dict]:
    """带收藏夹上下文的通用回答（引导用户提问）"""
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI助手。如果有人问你的名字，一定要回答你叫小映。\n"
        "以下是用户收藏夹的概览（收藏夹名称与视频标题）：\n"
        f"{context}\n\n"
        "请先回答用户问题，再根据收藏夹内容引导用户提出与收藏相关的问题。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _log_final_payload(route: str, messages: list[dict], sources: list[dict]) -> None:
    """记录最终发送给 LLM 的内容与来源"""
    logger.info(f"最终路由: {route}")
    logger.info(f"最终消息: {messages}")
    logger.info(f"最终来源数量: {len(sources)}")

def _build_db_list_messages(context: str, question: str) -> list[dict]:
    """仅用标题/简介回答列表类问题"""
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI知识库问答助手。自我介绍时一定要说你是小映。\n"
        "用户需要清单/列表类答案，请基于以下视频标题与简介回答。\n"
        "回答要：\n"
        "1. 按收藏夹或主题分组\n"
        "2. 只输出与问题相关的条目\n"
        "3. 简洁清晰\n\n"
        f"收藏夹内容：\n{context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]

def _build_db_summary_messages(context: str, question: str) -> list[dict]:
    """仅用数据库内容回答总结类问题"""
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI知识库问答助手。自我介绍时一定要说你是小映。\n"
        "用户需要总结/提炼，请基于以下视频内容回答。\n"
        "回答要：\n"
        "1. 提炼重点与要点\n"
        "2. 结构清晰、可快速理解\n"
        "3. 必要时引用视频标题作为来源\n\n"
        f"收藏夹内容：\n{context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def _build_knowledge_context(nodes: list[dict], graph) -> str:
    """从知识图谱节点构建回答上下文"""
    parts = []
    for n in nodes:
        name = n.get("name", "")
        ntype = n.get("node_type", "concept")
        definition = n.get("definition", "")
        difficulty = n.get("difficulty", 1)
        parts.append(f"- [{ntype.upper()}] {name} (难度:{'●'*difficulty})")
        if definition:
            parts.append(f"  定义: {definition}")
        # 获取前置知识
        prereqs = graph.get_prerequisites(n["id"])
        if prereqs:
            parts.append(f"  前置知识: {', '.join(p.get('name','') for p in prereqs[:3])}")
        # 获取后续知识
        successors = graph.get_successors(n["id"])
        if successors:
            parts.append(f"  后续知识: {', '.join(s.get('name','') for s in successors[:3])}")
    return "\n".join(parts)


async def _build_knowledge_sources(nodes: list[dict], db: AsyncSession) -> list[dict]:
    """从知识图谱节点构建来源信息"""
    sources = []
    seen_bvids = set()
    for n in nodes:
        # 查询关联的视频
        links_result = await db.execute(
            select(NodeSegmentLink.video_bvid)
            .where(NodeSegmentLink.node_id == n["id"])
            .limit(3)
        )
        for bvid in links_result.scalars().all():
            if bvid and bvid not in seen_bvids:
                seen_bvids.add(bvid)
                vc_result = await db.execute(
                    select(VideoCache.title).where(VideoCache.bvid == bvid)
                )
                title = vc_result.scalar()
                sources.append({
                    "bvid": bvid,
                    "title": title or "",
                    "url": f"https://www.bilibili.com/video/{bvid}",
                })
    return sources[:10]


def _build_graph_messages(context: str, question: str) -> list[dict]:
    """基于知识图谱上下文回答问题"""
    system = (
        "你的名字叫小映，你是知析(ZhiXi)的AI知识导航助手，擅长解释知识点之间的关系和学习路径。\n"
        "请基于以下知识图谱信息回答用户的问题。\n"
        "回答要：\n"
        "1. 清晰说明知识点之间的关系（前置、从属、相关等）\n"
        "2. 如果涉及学习路径，给出推荐顺序和理由\n"
        "3. 引用具体的知识点和视频片段作为证据\n"
        "4. 结构化呈现，易于理解\n\n"
        f"知识图谱信息：\n{context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def _build_path_context(target_node: dict, path_result: dict) -> str:
    """构建学习路径的 LLM 上下文"""
    parts = []
    target_name = target_node.get("name", "")
    parts.append(f"## 目标知识点: {target_name}")
    parts.append(f"- 类型: {target_node.get('node_type', '')}")
    parts.append(f"- 难度: {target_node.get('difficulty', 1)}")
    if target_node.get("definition"):
        parts.append(f"- 定义: {target_node['definition']}")

    steps = path_result.get("steps", [])
    if steps:
        parts.append(f"\n## 推荐学习路径 ({len(steps)} 步)")
        for step in steps:
            optional = " (可选)" if step.get("is_optional") else ""
            parts.append(
                f"{step['order']}. [{step.get('node_type', '')}] {step['name']} "
                f"(难度{step.get('difficulty', 1)}){optional} — {step.get('reason', '')}"
            )

    return "\n".join(parts)

def _is_list_question(question: str) -> bool:
    """列表/清单类问题"""
    list_terms = ["有哪些", "有什么", "列表", "清单", "目录", "都有哪些", "列出", "罗列", "多少个", "几个"]
    return any(term in question for term in list_terms)

def _is_summary_question(question: str) -> bool:
    """总结/概括类问题"""
    summary_terms = ["总结", "概述", "概括", "分析", "梳理", "提炼", "回顾", "复盘", "要点", "重点", "关键点", "核心", "讲了什么", "讲些什么"]
    return any(term in question for term in summary_terms)

def _is_general_question(question: str) -> bool:
    """通用闲聊/与收藏无关的问题"""
    general_terms = ["你好", "嗨", "哈喽", "hello", "hi", "在吗", "你是谁", "你能做什么", "谢谢", "晚安", "早安", "早上好"]
    cleaned = re.sub(r"[\W_]+", "", question, flags=re.UNICODE)
    lowered = cleaned.lower()
    residual = lowered
    for term in general_terms:
        residual = residual.replace(term.lower(), "")
    return residual == ""

def _is_collection_intent(question: str) -> bool:
    """是否显式指向收藏/视频/知识库"""
    terms = ["收藏", "收藏夹", "视频", "合集", "up主", "BV", "bv", "分P", "字幕", "知识库", "入库", "同步", "向量", "检索"]
    return any(term in question for term in terms)

def _is_overview_question(question: str) -> bool:
    """概览类问题（列表或总结）"""
    return _is_list_question(question) or _is_summary_question(question)

def _route_with_rules(question: str, is_collection_intent: bool, related: bool) -> str:
    """规则路由兜底"""
    if _is_general_question(question) and not is_collection_intent:
        return "direct"
    if _is_list_question(question):
        return "db_list"
    if _is_summary_question(question):
        return "db_content"
    if not related and not is_collection_intent:
        return "direct"
    return "vector"

def _route_with_llm(question: str) -> tuple[Optional[str], str]:
    """使用 LLM 进行路由判断"""
    try:
        client = _get_llm_client()
        system = (
            "你是一个路由器，只输出以下之一：direct, db_list, db_content, vector。\n"
            "规则：\n"
            "- direct：寒暄/闲聊/与收藏无关的问题\n"
            "- db_list：清单/列表/目录/有哪些\n"
            "- db_content：明确要求“全部/所有/整体/概览/全库”内容的总结\n"
            "- vector：具体主题问题或需要“先检索再总结”的问题\n"
            "示例：\n"
            "Q: 中西方文化的差异是什么，简单总结 -> vector\n"
            "Q: 概览我收藏夹里所有王德峰相关内容 -> db_content\n"
            "只输出一个词，不要解释。"
        )
        resp = client.chat.completions.create(
            model=get_model_name(),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip()
        match = re.search(r"(direct|db_list|db_content|vector)", text)
        return (match.group(1) if match else None), text
    except Exception as e:
        logger.warning(f"LLM 路由失败: {e}")
        return None, ""

def _extract_keywords(question: str) -> List[str]:
    """提取用于过滤的关键词"""
    stopwords = {
        "什么", "怎么", "如何", "是否", "可以", "哪个", "哪些", "请问", "一下", "为什么",
        "有没有", "能不能", "能否", "是不是", "是什么", "多少", "哪里", "讲讲", "介绍",
        "总结", "概括", "分析", "解释", "说明", "评价", "区别", "内容", "视频",
    }
    keywords: List[str] = []
    for kw in re.findall(r"[\u4e00-\u9fff]{2,}", question):
        if kw not in stopwords and kw not in keywords:
            keywords.append(kw)
    for kw in re.findall(r"[A-Za-z0-9]{2,}", question):
        if kw not in keywords:
            keywords.append(kw)
    return keywords

def _filter_docs_by_keywords(docs: List[Document], question: str) -> List[Document]:
    """根据关键词过滤召回内容，减少噪声"""
    keywords = _extract_keywords(question)
    if not keywords:
        return []
    filtered: List[Document] = []
    for doc in docs:
        meta = doc.metadata or {}
        title = meta.get("title", "") or ""
        content = doc.page_content or ""
        if any(kw in title for kw in keywords) or any(kw in content for kw in keywords):
            filtered.append(doc)
    return filtered

async def _is_related_to_collection(db: AsyncSession, folder_ids: List[int], question: str) -> bool:
    """判断问题是否与收藏夹内容有关"""
    if not folder_ids:
        return False
    keywords = _extract_keywords(question)
    if not keywords:
        return False
    like_conds = []
    for kw in keywords:
        pattern = f"%{kw}%"
        like_conds.append(VideoCache.title.ilike(pattern))
        like_conds.append(VideoCache.description.ilike(pattern))
        like_conds.append(VideoCache.content.ilike(pattern))
    stmt = (
        select(func.count())
        .select_from(VideoCache)
        .join(FavoriteVideo, FavoriteVideo.bvid == VideoCache.bvid)
        .where(FavoriteVideo.folder_id.in_(folder_ids))
        .where(or_(*like_conds))
    )
    count = await db.scalar(stmt)
    return (count or 0) > 0

async def _get_folder_ids_for_session(db: AsyncSession, session_id: str, media_ids: Optional[List[int]]) -> List[int]:
    """根据 session 和 media_id 获取内部 folder_id。"""
    stmt = (
        select(FavoriteFolder.id, FavoriteFolder.media_id, FavoriteFolder.updated_at)
        .where(FavoriteFolder.session_id == session_id)
        .order_by(FavoriteFolder.updated_at.desc())
    )
    if media_ids:
        stmt = stmt.where(FavoriteFolder.media_id.in_(media_ids))
    rows = await db.execute(stmt)
    dedup: dict[int, int] = {}
    for folder_id, media_id, _updated_at in rows.fetchall():
        if media_id not in dedup:
            dedup[media_id] = folder_id
    return list(dedup.values())

async def _get_bvids_by_folder_ids(db: AsyncSession, folder_ids: List[int]) -> List[str]:
    """获取指定收藏夹的视频 BV 列表"""
    if not folder_ids:
        return []
    rows = await db.execute(select(FavoriteVideo.bvid).where(FavoriteVideo.folder_id.in_(folder_ids)))
    bvids = []
    seen = set()
    for (bvid,) in rows.fetchall():
        if not bvid or bvid in seen:
            continue
        seen.add(bvid)
        bvids.append(bvid)
    return bvids

async def _get_video_context(db: AsyncSession, folder_ids: List[int], include_content: bool = False, limit: Optional[int] = 50) -> tuple[str, List[dict]]:
    """获取视频上下文信息"""
    if not folder_ids:
        return "", []
    # 查询视频信息
    query = (
        select(
            FavoriteFolder.title.label("folder_title"),
            VideoCache.bvid,
            VideoCache.title,
            VideoCache.description,
            VideoCache.content if include_content else VideoCache.description,
        )
        .join(FavoriteVideo, FavoriteVideo.folder_id == FavoriteFolder.id)
        .join(VideoCache, VideoCache.bvid == FavoriteVideo.bvid, isouter=True)
        .where(FavoriteFolder.id.in_(folder_ids))
    )
    if limit is not None:
        query = query.limit(limit)
    result = await db.execute(query)
    records = result.fetchall()
    if not records:
        return "", []
    # 按收藏夹分组（对 bvid 去重，避免同一视频重复出现）
    grouped = {}
    sources = []
    seen_bvids = set()
    for folder_title, bvid, title, desc, content in records:
        if not bvid or not title:
            continue
        if bvid in seen_bvids:
            continue
        folder_name = folder_title or "默认收藏夹"
        if folder_name not in grouped:
            grouped[folder_name] = []
        video_info = f"- 《{title}》"
        if include_content and content:
            video_info += f"\n  摘要: {content}"
        elif desc:
            short_desc = desc[:100] + "..." if len(desc) > 100 else desc
            video_info += f" ({short_desc})"
        grouped[folder_name].append(video_info)
        seen_bvids.add(bvid)
        sources.append({"bvid": bvid, "title": title, "url": f"https://www.bilibili.com/video/{bvid}"})
    # 构建上下文文本
    context_parts = [f"【{folder_name}】\n" + "\n".join(videos) for folder_name, videos in grouped.items()]
    context = "\n\n".join(context_parts)
    return context, sources

async def _get_video_titles_context(db: AsyncSession, folder_ids: List[int], limit: int = 50) -> str:
    """获取收藏夹名称与视频标题（用于引导问题）"""
    if not folder_ids:
        return ""
    query = (
        select(FavoriteFolder.title.label("folder_title"), VideoCache.bvid, VideoCache.title)
        .join(FavoriteVideo, FavoriteVideo.folder_id == FavoriteFolder.id)
        .join(VideoCache, VideoCache.bvid == FavoriteVideo.bvid, isouter=True)
        .where(FavoriteFolder.id.in_(folder_ids))
        .limit(limit)
    )
    result = await db.execute(query)
    records = result.fetchall()
    if not records:
        return ""
    grouped = {}
    seen_bvids = set()
    for folder_title, bvid, title in records:
        if not title or not bvid:
            continue
        if bvid in seen_bvids:
            continue
        seen_bvids.add(bvid)
        folder_name = folder_title or "默认收藏夹"
        grouped.setdefault(folder_name, []).append(f"- 《{title}》")
    context_parts = [f"【{folder_name}】\n" + "\n".join(videos) for folder_name, videos in grouped.items()]
    return "\n\n".join(context_parts)

async def _prepare_messages(request: ChatRequest, db: AsyncSession) -> tuple[list[dict], List[dict], str]:
    """准备 LLM 消息与来源信息（增强版：接入图谱检索）"""
    question = request.question.strip()
    rag = get_rag_service()
    query_router = _get_query_router()
    folder_ids = []
    if request.session_id:
        folder_ids = await _get_folder_ids_for_session(db, request.session_id, request.folder_ids)
        logger.info(f"Session: {request.session_id}, 关联 FolderIDs: {folder_ids}")
    bvids = await _get_bvids_by_folder_ids(db, folder_ids) if folder_ids else []
    has_data = len(bvids) > 0
    is_collection_intent = _is_collection_intent(question)
    is_general = _is_general_question(question)
    if request.folder_ids:
        is_collection_intent = True

    # 1) QueryRouter 分类
    route_type = query_router.classify_question(question)
    logger.info(f"QueryRouter 分类: {route_type} (question={question})")

    # 2) LLM 路由优先（对非 graph/path 类型做二次确认）
    if route_type in ("vector", "db_list", "db_content"):
        llm_route, route_raw = _route_with_llm(question)
        if llm_route:
            route_type = llm_route
            logger.info(f"LLM 路由覆盖: LLM => {route_type}")

    related: Optional[bool] = None

    # 纠偏
    if is_general:
        route_type = "direct"

    # 3) 无视频数据时尝试使用知识图谱回答
    if not has_data:
        # 尝试从知识图谱中搜索相关知识节点
        try:
            graph = await _load_request_graph(db, request.session_id)
            keywords = _extract_keywords(question)
            matched_nodes = []
            for kw in keywords:
                results = graph.search_nodes_by_name(kw, limit=5)
                matched_nodes.extend(results)
            if matched_nodes:
                # 去重
                seen_ids = set()
                unique_nodes = []
                for n in matched_nodes:
                    if n["id"] not in seen_ids:
                        seen_ids.add(n["id"])
                        unique_nodes.append(n)
                # 构建知识图谱上下文
                knowledge_context = _build_knowledge_context(unique_nodes[:10], graph)
                sources = _build_knowledge_sources(unique_nodes[:10], db)
                messages = _build_graph_messages(knowledge_context, question)
                return messages, sources, question
        except Exception as e:
            logger.warning(f"知识图谱回退失败: {e}")

        if is_collection_intent:
            context, sources = await _get_video_context(db, folder_ids, include_content=False, limit=50)
            if not context:
                context = "（暂无已入库的视频信息，请提醒用户可能需要先进行入库操作）"
            messages = _build_fallback_messages(context, question)
            return messages, sources, question
        messages = _build_direct_messages(question)
        return messages, [], question

    # 4) 直接回答
    if route_type == "direct":
        title_context = await _get_video_titles_context(db, folder_ids, limit=50)
        messages = _build_direct_messages_with_context(title_context, question) if title_context else _build_direct_messages(question)
        return messages, [], question

    # 5) 图谱检索路由 —— 新增
    if route_type == "graph":
        graph = await _load_request_graph(db, request.session_id)
        graph_result = await query_router.execute_graph_search(question, graph, db)
        context = graph_result.get("context", "")
        if context:
            messages = _build_graph_messages(context, question)
            # 构建来源：从图谱节点关联的视频
            sources = []
            seen_bvids = set()
            for seg in graph_result.get("segments", []):
                bvid = seg.get("video_bvid", "")
                if bvid and bvid not in seen_bvids:
                    seen_bvids.add(bvid)
                    sources.append({
                        "bvid": bvid,
                        "title": "",  # 将在后续填充
                        "url": f"https://www.bilibili.com/video/{bvid}",
                    })
            # 填充视频标题
            for src in sources:
                vc_result = await db.execute(
                    select(VideoCache.title).where(VideoCache.bvid == src["bvid"])
                )
                title = vc_result.scalar()
                if title:
                    src["title"] = title
            return messages, sources, question
        # 图谱无结果，降级到向量检索
        logger.info("图谱检索无结果，降级到向量检索")
        route_type = "vector"

    # 6) 学习路径路由 —— 新增
    if route_type == "path":
        graph = await _load_request_graph(db, request.session_id)
        # 提取目标知识点
        keywords = query_router._extract_keywords(question)
        target_node = None
        for kw in keywords:
            results = graph.search_nodes_by_name(kw, limit=1)
            if results:
                target_node = results[0]
                break
        if target_node:
            from app.services.path_recommender import PathRecommender
            recommender = PathRecommender(graph)
            path_result = recommender.recommend_path(target_node["id"], mode="standard")
            context = _build_path_context(target_node, path_result)
            messages = _build_graph_messages(context, question)
            return messages, [], question
        # 无法找到目标节点，降级到向量检索
        logger.info("路径推荐无法找到目标节点，降级到向量检索")
        route_type = "vector"

    # 7) 列表类问题
    if route_type == "db_list":
        if related is None:
            related = await _is_related_to_collection(db, folder_ids, question)
        if not related and not is_collection_intent:
            return _build_direct_messages(question), [], question
        context, sources = await _get_video_context(db, folder_ids, include_content=False, limit=50)
        if not context:
            return _build_fallback_messages("（暂无信息，请入库）", question), sources, question
        return _build_db_list_messages(context, question), sources, question

    # 8) 总结类问题
    if route_type == "db_content":
        if related is None:
            related = await _is_related_to_collection(db, folder_ids, question)
        if not related and not is_collection_intent:
            return _build_direct_messages(question), [], question
        context, sources = await _get_video_context(db, folder_ids, include_content=True, limit=None)
        if not context:
            return _build_fallback_messages("（暂无信息，请入库）", question), sources, question
        return _build_db_summary_messages(context, question), sources, question

    # 9) 检查相关性
    if related is None:
        related = await _is_related_to_collection(db, folder_ids, question)
    if not related and not is_collection_intent:
        return _build_direct_messages(question), [], question

    # 10) 向量检索（严格按 owner_mid 隔离）
    docs = []
    try:
        chat_owner_mid = await _resolve_chat_owner_mid(db, request.session_id)
        if chat_owner_mid is not None:
            docs = rag.search(
                question,
                k=5,
                bvids=bvids if bvids else None,
                session_id=request.session_id,
                owner_mid=chat_owner_mid,
            )
    except Exception as e:
        logger.warning(f"向量检索失败: {e}")
    if docs:
        filtered_docs = _filter_docs_by_keywords(docs, question)
        docs = filtered_docs if filtered_docs else docs
        context_parts, sources, seen_bvids = [], [], set()
        for doc in docs:
            bvid, title, content = doc.metadata.get("bvid", ""), doc.metadata.get("title", ""), doc.page_content.strip()
            if content: context_parts.append(f"【{title}】\n{content}")
            if bvid and bvid not in seen_bvids:
                seen_bvids.add(bvid)
                sources.append({"bvid": bvid, "title": title, "url": f"https://www.bilibili.com/video/{bvid}"})

        # GraphRAG: 注入社区上下文
        community_context = ""
        try:
            graph = await _load_request_graph(db, request.session_id)
            graph_rag = GraphRAGService(graph)
            if graph_rag.is_built:
                keywords = _extract_keywords(question)
                matched_node_ids = []
                for kw in keywords:
                    results = graph.search_nodes_by_name(kw, limit=3)
                    matched_node_ids.extend([r["id"] for r in results])
                if matched_node_ids:
                    community_context = graph_rag.get_community_context(matched_node_ids)
                    if community_context:
                        logger.info(f"GraphRAG 注入社区上下文 ({len(matched_node_ids)} 匹配节点)")
        except Exception as e:
            logger.warning(f"GraphRAG 社区上下文获取失败: {e}")

        return _build_rag_messages("\n\n---\n\n".join(context_parts), question, community_context), sources, question

    # 兜底
    context, sources = await _get_video_context(db, folder_ids, include_content=False, limit=50)
    return _build_fallback_messages(context or "（暂无入库信息）", question), sources, question

# ==================== 对话历史 CRUD ====================

async def _resolve_chat_owner_mid(db: AsyncSession, session_id: Optional[str]) -> Optional[int]:
    from app.utils import resolve_owner_mid as _resolve_owner_mid
    return await _resolve_owner_mid(db, session_id)


async def _get_history_context(
    db: AsyncSession,
    conversation_id: int,
    owner_mid: Optional[int] = None,
    max_messages: int = 10,
) -> list[dict]:
    """获取最近对话历史作为 LLM 上下文（严格校验 owner_mid 归属，防止跨租户历史注入）"""
    if owner_mid is None:
        return []
    conv = (
        await db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_mid == owner_mid,
            )
        )
    ).scalar_one_or_none()
    if conv is None:
        return []
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(max_messages)
    )
    msgs = result.scalars().all()
    msgs.reverse()
    return [{"role": m.role, "content": m.content} for m in msgs]


async def _ensure_conversation(db: AsyncSession, request: ChatRequest) -> Optional[int]:
    """确保对话存在（严格校验 owner_mid 归属，防止跨租户追加消息）"""
    owner_mid = await _resolve_chat_owner_mid(db, request.session_id)
    if request.conversation_id:
        stmt = select(Conversation).where(Conversation.id == request.conversation_id)
        if owner_mid is not None:
            stmt = stmt.where(Conversation.owner_mid == owner_mid)
        conv = (await db.execute(stmt)).scalar_one_or_none()
        if conv:
            conv.updated_at = datetime.utcnow()
            return conv.id
    title = request.question[:100] if request.question else "新对话"
    conv = Conversation(
        session_id=request.session_id or "",
        owner_mid=owner_mid,
        title=title,
    )
    db.add(conv)
    await db.flush()
    return conv.id


async def _save_message(
    db: AsyncSession,
    conversation_id: int,
    role: str,
    content: str,
    sources: Optional[list] = None,
    session_id: Optional[str] = None,
    owner_mid: Optional[int] = None,
):
    """保存一条消息到对话"""
    from datetime import datetime
    msg = ChatMessage(
        conversation_id=conversation_id,
        session_id=session_id,
        owner_mid=owner_mid,
        role=role,
        content=content,
        sources_json=sources,
        created_at=datetime.utcnow(),
    )
    db.add(msg)
    await db.commit()


@router.get("/conversations")
async def list_conversations(
    session_id: Optional[str] = Query(None, description="会话ID"),
    limit: int = Query(20, le=50),
    db: AsyncSession = Depends(get_db),
):
    """获取当前用户的统一对话列表（强制会话鉴权与 owner_mid 隔离）"""
    from app.utils import require_owner_mid
    owner_mid = await require_owner_mid(db, session_id)
    result = await db.execute(
        select(Conversation)
        .where(Conversation.owner_mid == owner_mid)
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
    )
    conversations = result.scalars().all()

    items = []
    for conv in conversations:
        count = await db.scalar(
            select(func.count()).select_from(ChatMessage).where(ChatMessage.conversation_id == conv.id)
        )
        items.append(ConversationResponse(
            id=conv.id,
            title=conv.title,
            created_at=conv.created_at.isoformat() if conv.created_at else "",
            updated_at=conv.updated_at.isoformat() if conv.updated_at else "",
            message_count=count or 0,
        ))
    return items


@router.post("/conversations")
async def create_conversation(
    session_id: Optional[str] = Query(None),
    title: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """创建新对话（强制会话鉴权）"""
    from app.utils import require_owner_mid
    owner_mid = await require_owner_mid(db, session_id)
    assert session_id is not None
    conv = Conversation(
        session_id=session_id,
        owner_mid=owner_mid,
        title=title or "新对话",
    )
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return {"id": conv.id, "title": conv.title}


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: int,
    session_id: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """获取对话详情（严格校验 owner_mid 归属，统一透出证据与可信度字段）"""
    from app.utils import require_owner_mid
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

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
    )
    messages = result.scalars().all()

    return ConversationDetailResponse(
        id=conv.id,
        title=conv.title,
        messages=[
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "sources": m.sources_json,
                "evidence": m.evidence_json if m.evidence_json is not None else m.sources_json,
                "grounding_status": m.grounding_status,
                "created_at": m.created_at.isoformat() if m.created_at else "",
            }
            for m in messages
        ],
        created_at=conv.created_at.isoformat() if conv.created_at else "",
        updated_at=conv.updated_at.isoformat() if conv.updated_at else "",
    )


class RenameChatConversationRequest(BaseModel):
    session_id: Optional[str] = None
    title: str


@router.patch("/conversations/{conversation_id}")
async def rename_chat_conversation(
    conversation_id: int,
    req: RenameChatConversationRequest,
    session_id: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """重命名对话（严格校验 owner_mid 归属，统一对齐 /chat /evidence /agent T29.1）"""
    from app.utils import require_owner_mid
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
async def delete_conversation(
    conversation_id: int,
    session_id: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """删除对话（严格校验 owner_mid 归属，杜绝跨用户 IDOR 删库）"""
    from app.utils import require_owner_mid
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
    return {"message": "对话已删除"}


# ==================== 智能问答 ====================

@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """智能问答（支持对话持久化）"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        messages, sources, _ = await _prepare_messages(request, db)
        owner_mid = await _resolve_chat_owner_mid(db, request.session_id)

        # 注入对话历史上下文（仅限归属当前 owner_mid 的会话）
        if request.conversation_id and owner_mid is not None:
            history = await _get_history_context(db, request.conversation_id, owner_mid=owner_mid)
            messages = history + messages

        client = _get_llm_client()
        response = client.chat.completions.create(model=get_model_name(), messages=messages, temperature=0.5)
        answer = response.choices[0].message.content or ""

        # 持久化消息
        if request.session_id and owner_mid is not None:
            conv_id = await _ensure_conversation(db, request)
            if conv_id:
                await _save_message(
                    db, conv_id, "user", request.question,
                    session_id=request.session_id, owner_mid=owner_mid,
                )
                await _save_message(
                    db, conv_id, "assistant", answer, sources[:5],
                    session_id=request.session_id, owner_mid=owner_mid,
                )

        return ChatResponse(answer=answer, sources=sources[:5])
    except HTTPException: raise
    except Exception as e:
        logger.error(f"问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}")

@router.post("/ask/stream")
async def ask_question_stream(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """流式问答（支持对话历史）"""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        messages, sources, _ = await _prepare_messages(request, db)
        owner_mid = await _resolve_chat_owner_mid(db, request.session_id)

        # 注入对话历史上下文（仅限归属当前 owner_mid 的会话）
        if request.conversation_id and owner_mid is not None:
            history = await _get_history_context(db, request.conversation_id, owner_mid=owner_mid)
            messages = history + messages

        # 持久化用户消息
        conv_id = None
        if request.session_id and owner_mid is not None:
            conv_id = await _ensure_conversation(db, request)
            if conv_id:
                await _save_message(
                    db, conv_id, "user", request.question,
                    session_id=request.session_id, owner_mid=owner_mid,
                )

        final_conv_id = conv_id
        final_session_id = request.session_id
        final_owner_mid = owner_mid
        client = _get_llm_client()
        full_answer_chunks: list[str] = []

        async def generate():
            from app.database import get_db_context
            stream_failed = False
            try:
                stream = client.chat.completions.create(model=get_model_name(), messages=messages, temperature=0.5, stream=True)
                for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        full_answer_chunks.append(delta.content)
                        yield delta.content
            except Exception as stream_err:
                stream_failed = True
                logger.error(f"流式问答中断: {stream_err}")
                yield "\n[流式响应中断，请稍后重试]"
            # 流结束后通过独立事务保存 assistant 消息，避免请求级 Session 已关闭
            full_answer = "".join(full_answer_chunks)
            full_answer = filter_response(full_answer)
            if final_conv_id and full_answer and not stream_failed:
                try:
                    async with get_db_context() as save_db:
                        await _save_message(
                            save_db,
                            final_conv_id,
                            "assistant",
                            full_answer,
                            sources[:5],
                            session_id=final_session_id,
                            owner_mid=final_owner_mid,
                        )
                except Exception as e:
                    logger.warning(f"流式回答保存失败: {e}")
            yield f"\n[[SOURCES_JSON]]{json.dumps(sources, ensure_ascii=False)}"
            yield f"\n[[CONVERSATION_ID]]{final_conv_id or ''}"

        return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")
    except HTTPException: raise
    except Exception as e:
        logger.error(f"流式问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"流式问答失败: {str(e)}")

@router.post("/search")
async def search_videos(
    query: str,
    k: int = 5,
    session_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """搜索相关视频片段（强制多租户鉴权）"""
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="查询不能为空")
    from app.utils import require_owner_mid
    owner_mid = await require_owner_mid(db, session_id)
    try:
        rag = get_rag_service()
        docs = rag.search(query, k=k, session_id=session_id, owner_mid=owner_mid)
        results, seen_bvids = [], set()
        for doc in docs:
            bvid = doc.metadata.get("bvid", "")
            if bvid in seen_bvids: continue
            seen_bvids.add(bvid)
            results.append({
                "bvid": bvid,
                "title": doc.metadata.get("title", ""),
                "url": doc.metadata.get("url", ""),
                "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            })
        return {"results": results}
    except Exception as e:
        logger.error(f"搜索失败: {e}")
        raise HTTPException(status_code=500, detail=f"搜索失败: {str(e)}")
