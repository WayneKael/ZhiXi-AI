"""
知析 ZhiXi v3.0 — 成员 A 模块一（G1 底座）自动化回归测试套件

覆盖:
- T01.3: 黄金基准集校验脚本
- T02.1–T02.4: 多租户会话鉴权、检索/学习路径/向量库/重编译/证据问答隔离
- T03.1–T03.3: SRS 评分与归属校验、知识对战防泄题与服务端判题
- T05.1: /system/capabilities 预检与占位符密钥过滤（零密钥泄露）
- T06.1–T06.3: 移除 web_research、禁用规则假节点、CompileAbortError 严格错误码
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import get_db
from app.main import app
from app.models import (
    Base,
    Claim,
    Concept,
    ContentSource,
    KnowledgeNode,
    NodeSegmentLink,
    SRSRecord,
    Segment,
    UserCollection,
    UserSession,
    VideoCache,
    VideoContent,
)
from app.services.evidence_qa import _retrieve_evidence
from app.services.knowledge_compiler import CompileAbortError, compile_video
from app.services.llm_provider import is_valid_secret
from app.services.rag import RAGService
from app.utils import is_demo_session_id, require_owner_mid


@pytest_asyncio.fixture
async def db_session(tmp_path):
    db_file = tmp_path / "test_wave1.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    async with session_factory() as session:
        # 预置两个真实用户会话 + 一个失效会话
        session.add_all([
            UserSession(session_id="sess_user_a", bili_mid=10001, bili_uname="UserA", is_valid=True),
            UserSession(session_id="sess_user_b", bili_mid=10002, bili_uname="UserB", is_valid=True),
            UserSession(session_id="sess_expired", bili_mid=10003, bili_uname="Expired", is_valid=False),
        ])
        await session.commit()
        yield session

    app.dependency_overrides.clear()
    await engine.dispose()


@pytest_asyncio.fixture
async def client(db_session):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# =====================================================================
# T01.3: 黄金评测基准集校验
# =====================================================================

def test_benchmark_fixture_verify():
    from scripts.load_benchmark_fixture import load_fixture, verify_fixture

    stats = verify_fixture(load_fixture())
    assert stats["videos"] == 4
    assert stats["qa_pairs"] == 10
    assert stats["out_of_scope"] == 2
    assert stats["quiz_items"] == 15
    assert stats["edges"] == 4


# =====================================================================
# T02: 多租户会话鉴权与严格数据隔离 (pytest -k isolation)
# =====================================================================

@pytest.mark.asyncio
async def test_t02_1_require_owner_mid_isolation(db_session: AsyncSession):
    assert is_demo_session_id("demo_session") is True
    assert is_demo_session_id("demo_guest_1") is True
    assert is_demo_session_id("sess_user_a") is False
    assert is_demo_session_id(None) is False

    assert await require_owner_mid(db_session, "demo_session") == 0
    assert await require_owner_mid(db_session, "sess_user_a") == 10001
    assert await require_owner_mid(db_session, "sess_user_b") == 10002

    for bad in (None, "", "   ", "bad_token", "sess_expired", "demo invalid space"):
        with pytest.raises(HTTPException) as exc:
            await require_owner_mid(db_session, bad)
        assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_t02_2_search_and_learning_path_isolation(client: AsyncClient, db_session: AsyncSession):
    # 写入用户 A (10001) 私有节点
    private_node = KnowledgeNode(
        node_type="concept",
        name="私密拓扑算法",
        normalized_name="私密拓扑算法",
        definition="仅用户A可见的私有核心知识点定义",
        difficulty=3,
        confidence=0.9,
        source_count=3,
        review_status="approved",
        session_id="sess_user_a",
        owner_mid=10001,
    )
    db_session.add(private_node)
    await db_session.commit()

    # 匿名与失效会话全部返回 401
    for path in (
        "/search?q=私密",
        "/search/nodes?q=私密",
        "/search/videos?q=私密",
        "/search/segments?q=私密",
        "/learning-path/search?q=私密",
        "/learning-path/topics",
    ):
        resp_anon = await client.get(path)
        assert resp_anon.status_code == 401, f"{path} should reject anonymous with 401"
        sep = "&" if "?" in path else "?"
        resp_exp = await client.get(f"{path}{sep}session_id=sess_expired")
        assert resp_exp.status_code == 401, f"{path} should reject expired session with 401"

    # 用户 B 与 demo_session 均不可见用户 A 私有节点
    for other_sess in ("sess_user_b", "demo_session"):
        r_search = await client.get(f"/search?q=私密拓扑&type=nodes&session_id={other_sess}")
        assert r_search.status_code == 200
        assert r_search.json()["nodes"] == []

        r_lp = await client.get(f"/learning-path/search?q=私密拓扑&session_id={other_sess}")
        assert r_lp.status_code == 200
        assert r_lp.json() == []

    # 用户 A 可正常检索到自己的节点
    r_owner = await client.get("/search?q=私密拓扑&type=nodes&session_id=sess_user_a")
    assert r_owner.status_code == 200
    assert len(r_owner.json()["nodes"]) == 1
    assert r_owner.json()["nodes"][0]["name"] == "私密拓扑算法"

    r_lp_owner = await client.get("/learning-path/search?q=私密拓扑&session_id=sess_user_a")
    assert r_lp_owner.status_code == 200
    assert len(r_lp_owner.json()) == 1


def test_t02_3_rag_vector_store_owner_mid_isolation():
    rag = object.__new__(RAGService)
    rag.collection_name = "test_collection"
    rag.text_splitter = MagicMock()
    rag.text_splitter.split_text.return_value = ["递归终止条件可以防止栈溢出"]

    captured_docs = []
    mock_vs = MagicMock()
    mock_vs.add_documents.side_effect = lambda docs: captured_docs.extend(docs)
    mock_vs.similarity_search.return_value = []
    rag.vectorstore = mock_vs

    video = VideoContent(
        bvid="BV1ISOLATION1",
        title="递归精讲",
        content="递归终止条件可以防止栈溢出并且保证问题规模收敛",
        source=ContentSource.SUBTITLE,
    )

    # 未传 owner_mid 必须拒绝写入与检索
    with pytest.raises(ValueError):
        rag.add_video_content(video, session_id="sess_user_a")
    with pytest.raises(ValueError):
        rag.search("递归", k=3)

    count = rag.add_video_content(video, session_id="sess_user_a", owner_mid=10001)
    assert count == 1
    assert captured_docs[0].metadata["owner_mid"] == 10001

    rag.search("递归", k=3, rerank=False, owner_mid=10002)
    mock_vs.similarity_search.assert_called_with("递归", k=3, filter={"owner_mid": 10002})

    rag.search("递归", k=3, bvids=["BV1ISOLATION1"], rerank=False, owner_mid=10002)
    mock_vs.similarity_search.assert_called_with(
        "递归",
        k=3,
        filter={"$and": [{"owner_mid": 10002}, {"bvid": {"$in": ["BV1ISOLATION1"]}}]},
    )


@pytest.mark.asyncio
async def test_t02_3_recompile_does_not_delete_other_owner_isolation(db_session: AsyncSession, monkeypatch):
    bvid = "BV1SHARED001"
    db_session.add(
        VideoCache(bvid=bvid, title="共享课程视频", duration=300, source_type="bilibili", data_owner_mid=10001)
    )
    seg_a = Segment(
        video_bvid=bvid,
        segment_index=0,
        start_time=0.0,
        end_time=60.0,
        raw_text="用户A的私有字幕片段内容，包含动态规划状态转移方程详细推导过程说明",
        cleaned_text="用户A的私有字幕片段内容，包含动态规划状态转移方程详细推导过程说明",
        source_type="subtitle",
        session_id="sess_user_a",
        owner_mid=10001,
    )
    concept_a = Concept(
        session_id="sess_user_a",
        owner_mid=10001,
        name="用户A私有动态规划",
        normalized_name="用户a私有动态规划",
        definition="仅属于用户A的动态规划概念",
        video_bvid=bvid,
    )
    db_session.add_all([seg_a, concept_a])
    await db_session.flush()
    db_session.add(
        Claim(
            session_id="sess_user_a",
            owner_mid=10001,
            concept_id=concept_a.id,
            statement="用户A的动态规划状态转移方程推导",
            segment_id=seg_a.id,
            video_bvid=bvid,
            start_time=0.0,
            end_time=60.0,
            raw_text=seg_a.raw_text,
        )
    )
    await db_session.commit()

    # 用户 B 重编译同一个 bvid
    fake_fetcher = MagicMock()
    fake_fetcher.bili = MagicMock()
    fake_fetcher.fetch_segments = AsyncMock(return_value=[
        {
            "segment_index": 0,
            "start_time": 10.0,
            "end_time": 90.0,
            "raw_text": "用户B重新编译的二分查找课程讲解：二分查找要求搜索区间满足单调性，每次比较中点即可将搜索范围减半，时间复杂度稳定为对数级别 O(log n)。",
            "source_type": "subtitle",
            "confidence": 0.95,
        }
    ])

    fake_llm_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({
                        "concepts": [{"name": "二分查找", "definition": "在单调区间上将搜索范围减半的算法", "difficulty": 2}],
                        "claims": [{
                            "concept": "二分查找",
                            "statement": "二分查找要求搜索区间满足单调性并且时间复杂度为对数级别",
                            "type": "definition",
                            "confidence": 0.9,
                        }],
                        "prerequisites": [],
                    }, ensure_ascii=False)
                )
            )
        ]
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=fake_llm_resp)

    monkeypatch.setattr("app.services.knowledge_compiler.is_llm_configured", lambda: True)
    monkeypatch.setattr("app.services.knowledge_compiler._get_client", lambda: fake_client)

    res = await compile_video(
        db=db_session,
        bvid=bvid,
        session_id="sess_user_b",
        content_fetcher=fake_fetcher,
        owner_mid=10002,
    )
    assert res["concept_count"] == 1

    # 用户 A 的 Segment / Concept / Claim 必须 100% 完好无损
    a_segments = await db_session.scalar(
        select(func.count()).select_from(Segment).where(Segment.video_bvid == bvid, Segment.owner_mid == 10001)
    )
    a_claims = await db_session.scalar(
        select(func.count()).select_from(Claim).where(Claim.video_bvid == bvid, Claim.owner_mid == 10001)
    )
    a_concepts = await db_session.scalar(
        select(func.count()).select_from(Concept).where(Concept.owner_mid == 10001)
    )
    assert a_segments == 1
    assert a_claims == 1
    assert a_concepts == 1


@pytest.mark.asyncio
async def test_t02_4_evidence_qa_bvid_isolation(client: AsyncClient, db_session: AsyncSession):
    bvid = "BV1EVIDENCE1"
    c_a = Concept(
        session_id="sess_user_a",
        owner_mid=10001,
        name="红黑树平衡旋转",
        normalized_name="红黑树平衡旋转",
        definition="用户A私有红黑树旋转笔记",
        video_bvid=bvid,
    )
    db_session.add(c_a)
    await db_session.flush()
    db_session.add(
        Claim(
            session_id="sess_user_a",
            owner_mid=10001,
            concept_id=c_a.id,
            statement="红黑树通过左旋右旋与重新着色维持黑高平衡",
            video_bvid=bvid,
            start_time=12.0,
            end_time=45.0,
            raw_text="红黑树通过左旋右旋与重新着色维持黑高平衡",
        )
    )
    await db_session.commit()

    # 匿名调用 /evidence/ask 和 /evidence/ask/stream 必须 401
    r1 = await client.post("/evidence/ask", json={"question": "红黑树平衡旋转是什么", "bvid": bvid})
    assert r1.status_code == 401
    r2 = await client.post("/evidence/ask/stream", json={"question": "红黑树平衡旋转是什么", "bvid": bvid})
    assert r2.status_code == 401

    # 用户 B 即使传入相同 bvid 也绝不可读到用户 A 的概念与论断
    with patch("app.services.evidence_qa.RAGService") as mock_rag_cls:
        mock_rag_cls.return_value.search.return_value = []
        _ctx_b, items_b, count_b = await _retrieve_evidence(
            db_session, "红黑树平衡旋转怎么操作", session_id="sess_user_b", bvid=bvid, owner_mid=10002
        )
        assert count_b == 0
        assert items_b == []

        _ctx_a, items_a, count_a = await _retrieve_evidence(
            db_session, "红黑树平衡旋转怎么操作", session_id="sess_user_a", bvid=bvid, owner_mid=10001
        )
        assert count_a == 1
        assert len(items_a) == 1


# =====================================================================
# T03: SRS 复习校验与知识对战防泄题
# =====================================================================

@pytest.mark.asyncio
async def test_t03_srs_quality_and_ownership_guard(client: AsyncClient, db_session: AsyncSession):
    node_a = KnowledgeNode(
        node_type="concept",
        name="递归与调用栈",
        normalized_name="递归与调用栈",
        definition="函数调用自身并依赖调用栈保存上下文帧的机制",
        difficulty=2,
        confidence=0.9,
        source_count=2,
        session_id="sess_user_a",
        owner_mid=10001,
    )
    db_session.add(node_a)
    await db_session.commit()

    # quality 超界 -> 422
    for bad_q in (99, -1, 6):
        resp = await client.post(
            "/srs/review",
            json={"session_id": "sess_user_a", "node_id": node_a.id, "quality": bad_q},
        )
        assert resp.status_code == 422

    # 用户 B 越权提交用户 A 的 node_id -> 404 且零脏写
    resp_cross = await client.post(
        "/srs/review",
        json={"session_id": "sess_user_b", "node_id": node_a.id, "quality": 4},
    )
    assert resp_cross.status_code == 404
    dirty_count = await db_session.scalar(
        select(func.count()).select_from(SRSRecord).where(SRSRecord.session_id == "sess_user_b")
    )
    assert dirty_count == 0

    # 用户 A 本人合法提交 -> 200
    resp_ok = await client.post(
        "/srs/review",
        json={"session_id": "sess_user_a", "node_id": node_a.id, "quality": 4},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.json()["node_id"] == node_a.id


@pytest.mark.asyncio
async def test_t03_3_game_challenge_no_answer_leak_and_server_grading(client: AsyncClient, db_session: AsyncSession):
    # 为 demo_session (owner_mid=0) 准备 4 个高质量概念节点
    concepts = [
        ("二分查找算法", "在满足单调性的区间上通过中点比较不断减半搜索范围的高效检索算法。"),
        ("深度优先算法", "沿着分支尽可能深入探索并在到达边界后回溯的图与树遍历算法。"),
        ("动态规划算法", "利用最优子结构与重叠子问题通过状态转移方程缓存子问题解的方法。"),
        ("分治排序算法", "将大问题划分为若干独立同构子问题递归求解后再合并结果的策略。"),
    ]
    for name, definition in concepts:
        db_session.add(
            KnowledgeNode(
                node_type="concept",
                name=name,
                normalized_name=name.lower(),
                definition=definition,
                difficulty=2,
                confidence=0.92,
                source_count=3,
                review_status="approved",
                session_id="demo_session",
                owner_mid=0,
            )
        )
    await db_session.commit()

    # 匿名发题 -> 401
    r_anon = await client.get("/game/challenge")
    assert r_anon.status_code == 401

    # 正常发题：必须含 challenge_id，绝不含 correct_option 与 node_a.definition
    r_ch = await client.get("/game/challenge?session_id=demo_session")
    assert r_ch.status_code == 200
    data = r_ch.json()
    assert data.get("challenge_id")
    assert "correct_option" not in data
    assert "definition" not in data["node_a"]
    assert len(data["options"]) == 4

    challenge_id = data["challenge_id"]

    # 其他用户不能越权提交该 challenge_id
    r_hijack = await client.post(
        "/game/answer",
        json={"session_id": "sess_user_a", "challenge_id": challenge_id, "answer": "A"},
    )
    assert r_hijack.status_code == 404

    # 原用户提交答案 -> 服务端判题返回 correct_option 与 is_correct
    r_ans = await client.post(
        "/game/answer",
        json={"session_id": "demo_session", "challenge_id": challenge_id, "answer": "A", "duration_ms": 1800},
    )
    assert r_ans.status_code == 200
    ans_data = r_ans.json()
    assert ans_data["correct_option"] in ("A", "B", "C", "D")
    assert ans_data["is_correct"] == (ans_data["correct_option"] == "A")
    assert ans_data["explanation"]

    # 同一 challenge_id 不可重复提交刷分
    r_replay = await client.post(
        "/game/answer",
        json={"session_id": "demo_session", "challenge_id": challenge_id, "answer": ans_data["correct_option"]},
    )
    assert r_replay.status_code == 404


# =====================================================================
# T05.1: /system/capabilities 预检与密钥过滤
# =====================================================================

@pytest.mark.asyncio
async def test_t05_1_system_capabilities_and_secret_filter(client: AsyncClient, monkeypatch):
    assert is_valid_secret("") is False
    assert is_valid_secret("sk-your-dashscope-api-key") is False
    assert is_valid_secret("changeme") is False
    assert is_valid_secret("你的APIpassword") is False
    assert is_valid_secret("<your-token>") is False
    assert is_valid_secret("real_live_credential_9876543210") is True

    # 填入占位符时 llm_ready 必须为 False
    monkeypatch.setattr(settings, "llm_provider", "dashscope")
    monkeypatch.setattr(settings, "openai_api_key", "sk-your-key")
    monkeypatch.setattr(settings, "openai_base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setattr(settings, "llm_model", "qwen3-max")

    r_placeholder = await client.get("/system/capabilities")
    assert r_placeholder.status_code == 200
    body = r_placeholder.json()
    assert body["llm_ready"] is False
    for required_key in (
        "llm_ready", "llm_provider", "rds_ready", "redis_ready",
        "obs_ready", "ocr_ready", "sis_ready", "celia_a2a_ready",
        "ffmpeg_ready", "demo_ready", "missing_hints",
    ):
        assert required_key in body

    # 填入真实密钥时 llm_ready=True，且响应体绝不能包含任何密钥子串
    secret_val = "live_maas_secret_token_99887766"
    monkeypatch.setattr(settings, "llm_provider", "maas")
    monkeypatch.setattr(settings, "huawei_maas_api_key", secret_val)
    monkeypatch.setattr(settings, "huawei_maas_base_url", "https://maas.cn-north-4.myhuaweicloud.com/v1")
    monkeypatch.setattr(settings, "huawei_maas_model", "DeepSeek-V3")

    r_real = await client.get("/system/capabilities")
    assert r_real.status_code == 200
    assert r_real.json()["llm_ready"] is True
    assert r_real.json()["llm_provider"] == "maas"
    raw_text = r_real.text
    assert secret_val not in raw_text
    assert "99887766" not in raw_text
    assert "live_maas" not in raw_text


# =====================================================================
# T06: 严格真实文本编译与防伪拦截
# =====================================================================

def test_t06_1_2_no_web_research_or_rule_fallback_in_compiler():
    compiler_src = Path("app/services/knowledge_compiler.py").read_text(encoding="utf-8")
    assert "app.services.web_research" not in compiler_src
    assert "_compile_segment_rules" not in compiler_src
    assert "_supplement_from_title" not in compiler_src


@pytest.mark.asyncio
async def test_t06_3_strict_compiler_abort_codes(db_session: AsyncSession, monkeypatch):
    # Case 1: 纯音乐/无有效字幕 (<50 字) -> NO_TRANSCRIPT_AVAILABLE
    fetcher_empty = MagicMock()
    fetcher_empty.bili = MagicMock()
    fetcher_empty.bili.get_video_info = AsyncMock(return_value=None)
    fetcher_empty.fetch_segments = AsyncMock(return_value=[
        {"segment_index": 0, "start_time": 0, "end_time": 10, "raw_text": "纯音乐无字幕", "source_type": "basic"}
    ])

    with pytest.raises(CompileAbortError) as exc1:
        await compile_video(
            db=db_session,
            bvid="BV1MUSIC0001",
            session_id="sess_user_a",
            content_fetcher=fetcher_empty,
            owner_mid=10001,
        )
    assert exc1.value.error_code == "NO_TRANSCRIPT_AVAILABLE"
    assert await db_session.scalar(select(func.count()).select_from(Concept)) == 0

    # Case 2: 有效字幕 >= 50 字但未配置有效 LLM Key -> LLM_NOT_CONFIGURED，且零伪造节点
    fetcher_valid = MagicMock()
    fetcher_valid.bili = MagicMock()
    fetcher_valid.bili.get_video_info = AsyncMock(return_value=None)
    fetcher_valid.fetch_segments = AsyncMock(return_value=[
        {
            "segment_index": 0,
            "start_time": 0,
            "end_time": 60,
            "raw_text": "本节课系统讲解递归函数终止条件、调用栈空间复杂度分析以及分治法主定理推导全过程，确保每个步骤有严格数学依据。",
            "source_type": "subtitle",
        }
    ])

    monkeypatch.setattr(settings, "llm_provider", "maas")
    monkeypatch.setattr(settings, "huawei_maas_api_key", "")
    with pytest.raises(CompileAbortError) as exc2:
        await compile_video(
            db=db_session,
            bvid="BV1NOKEY0001",
            session_id="sess_user_a",
            content_fetcher=fetcher_valid,
            owner_mid=10001,
        )
    assert exc2.value.error_code == "LLM_NOT_CONFIGURED"
    assert await db_session.scalar(select(func.count()).select_from(Concept)) == 0

    # Case 3: LLM 返回空概念 -> EMPTY_CONCEPTS_EXTRACTED，不再标 completed 假成功
    fake_empty_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"concepts":[],"claims":[],"prerequisites":[]}'))]
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=fake_empty_resp)
    monkeypatch.setattr("app.services.knowledge_compiler.is_llm_configured", lambda: True)
    monkeypatch.setattr("app.services.knowledge_compiler._get_client", lambda: fake_client)

    with pytest.raises(CompileAbortError) as exc3:
        await compile_video(
            db=db_session,
            bvid="BV1EMPTY0001",
            session_id="sess_user_a",
            content_fetcher=fetcher_valid,
            owner_mid=10001,
        )
    assert exc3.value.error_code == "EMPTY_CONCEPTS_EXTRACTED"


@pytest.mark.asyncio
async def test_t06_3_compile_router_status_exposes_error_code(client: AsyncClient, db_session: AsyncSession, monkeypatch):
    from app.routers import compile as compile_router
    from contextlib import asynccontextmanager

    task_id = "test_task_no_transcript"

    async def fake_compile_video(**kwargs):
        raise CompileAbortError("NO_TRANSCRIPT_AVAILABLE", "无有效字幕文本")

    class DummyBili:
        def __init__(self, *args, **kwargs):
            pass

        async def get_video_info(self, bvid):
            return None

        async def close(self):
            pass

    @asynccontextmanager
    async def fake_db_ctx():
        yield db_session

    monkeypatch.setattr(compile_router, "compile_video", fake_compile_video)
    monkeypatch.setattr(compile_router, "BilibiliService", DummyBili)
    monkeypatch.setattr(compile_router, "get_session", AsyncMock(return_value={"cookies": {}}))
    monkeypatch.setattr(compile_router, "get_db_context", fake_db_ctx)

    await compile_router._compile_video_task(task_id, "BV1MUSIC999", "demo_session", owner_mid=0)
    resp = await client.get(f"/compile/status/{task_id}?session_id=demo_session")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "failed"
    assert body["stage"] == "failed"
    assert body["error_code"] == "NO_TRANSCRIPT_AVAILABLE"
