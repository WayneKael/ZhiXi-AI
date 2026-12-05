"""
知析 ZhiXi v3.0 — 小艺开放平台云 A2A 智能体“小映”专项技能单测 (T26.1 / C09)

验收要求：pytest test/test_harmony_agent.py 4 项以上单测全部 PASS。
覆盖技能：
1. Agent Card & 技能清单声明完整性
2. 概念定义查询 (query_concept)
3. 视频秒数证据溯源 (locate_video_evidence)
4. 今日待复习清单查询 (list_due_reviews)
5. 多端学习断点与进度查询 (query_learning_progress)
6. 多租户严格隔离（用户 B 的语音查询绝不命中用户 A 的私有课程）
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models import (
    Base,
    Claim,
    Concept,
    KnowledgeNode,
    LearningProgress,
    SRSRecord,
    Segment,
    UserSession,
    VideoCache,
)
from app.services.harmony_agent import AGENT_CARD, AGENT_SKILLS, execute_celia_skill


@pytest_asyncio.fixture
async def db_session(tmp_path):
    db_file = tmp_path / "test_harmony_agent.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        session.add_all([
            UserSession(session_id="sess_a", bili_mid=50001, bili_uname="Alice", is_valid=True),
            UserSession(session_id="sess_b", bili_mid=50002, bili_uname="Bob", is_valid=True),
        ])
        session.add(
            VideoCache(
                bvid="BV1HARMONY01",
                title="数据结构：递归与分治精讲",
                owner_mid=888888,
                data_owner_mid=50001,
                duration=900,
            )
        )
        seg = Segment(
            session_id="sess_a",
            owner_mid=50001,
            video_bvid="BV1HARMONY01",
            segment_index=0,
            start_time=135.0,
            end_time=172.0,
            raw_text="递归终止条件是防止栈溢出的核心边界，必须先于递归调用判断。",
            cleaned_text="递归终止条件是防止栈溢出的核心边界，必须先于递归调用判断。",
            modality_type="subtitle",
        )
        session.add(seg)
        await session.flush()

        c = Concept(
            session_id="sess_a",
            owner_mid=50001,
            name="递归终止条件",
            normalized_name="递归终止条件",
            definition="使递归调用停止展开的基础情形（Base Case），缺少它会导致无限递归与栈溢出。",
            video_bvid="BV1HARMONY01",
        )
        session.add(c)
        await session.flush()

        session.add(
            Claim(
                session_id="sess_a",
                owner_mid=50001,
                concept_id=c.id,
                segment_id=seg.id,
                video_bvid="BV1HARMONY01",
                statement="递归终止条件必须先于自我调用执行以防止栈溢出。",
                start_time=135.0,
                end_time=172.0,
                raw_text="递归终止条件是防止栈溢出的核心边界。",
                confidence=0.95,
            )
        )

        kn = KnowledgeNode(
            session_id="sess_a",
            owner_mid=50001,
            node_type="concept",
            name="递归终止条件",
            normalized_name="递归终止条件",
            definition="使递归调用停止展开的基础情形（Base Case），缺少它会导致无限递归与栈溢出。",
            confidence=0.95,
            source_count=2,
        )
        session.add(kn)
        await session.flush()

        session.add(
            SRSRecord(
                session_id="sess_a",
                node_id=kn.id,
                easiness_factor=2.3,
                interval_days=1,
                repetitions=1,
                next_review_date=datetime.utcnow() - timedelta(hours=3),
            )
        )
        session.add(
            LearningProgress(
                owner_mid=50001,
                source_type="bilibili",
                source_id="BV1HARMONY01",
                page_cid=1001,
                last_position_sec=248.5,
                duration_sec=900.0,
                progress_pct=27.6,
            )
        )
        await session.commit()
        yield session

    await engine.dispose()


def test_agent_card_and_skills_manifest():
    assert AGENT_CARD["name"]
    assert "endpoints" in AGENT_CARD
    endpoints = AGENT_CARD["endpoints"]
    for key in ("init", "chat", "clear_context", "terminate"):
        assert key in endpoints
    assert len(AGENT_SKILLS) == 6
    skill_ids = {s["id"] for s in AGENT_SKILLS}
    assert "EvidenceTraceSkill" in skill_ids
    assert "ReviewPlanSkill" in skill_ids
    assert "ProgressSyncSkill" in skill_ids
    assert "KnowledgeSearchSkill" in skill_ids


@pytest.mark.asyncio
async def test_celia_skill_locate_video_evidence_timestamp(db_session):
    res = await execute_celia_skill(
        db=db_session,
        query="帮我查一下递归终止条件在视频哪一秒讲的？",
        owner_mid=50001,
        session_id="sess_a",
    )
    assert res["skill_used"] == "EvidenceTraceSkill"
    assert len(res["citations"]) >= 1
    first = res["citations"][0]
    assert first["bvid"] == "BV1HARMONY01"
    assert first["start_time"] == 135


@pytest.mark.asyncio
async def test_celia_skill_query_concept_definition(db_session):
    res = await execute_celia_skill(
        db=db_session,
        query="解释一下递归终止条件的概念定义",
        owner_mid=50001,
        session_id="sess_a",
    )
    assert res["skill_used"] in ("EvidenceTraceSkill", "ConceptExplainSkill", "KnowledgeSearchSkill")
    assert "递归终止条件" in res["reply"]
    assert "Base Case" in res["reply"] or "栈溢出" in res["reply"]


@pytest.mark.asyncio
async def test_celia_skill_list_due_reviews(db_session):
    res = await execute_celia_skill(
        db=db_session,
        query="今天我有哪些知识点需要复习？",
        owner_mid=50001,
        session_id="sess_a",
    )
    assert res["skill_used"] == "ReviewPlanSkill"
    assert "递归终止条件" in res["reply"]


@pytest.mark.asyncio
async def test_celia_skill_query_learning_progress(db_session):
    res = await execute_celia_skill(
        db=db_session,
        query="我上次视频看到哪里了？查一下最近学习断点进度",
        owner_mid=50001,
        session_id="sess_a",
    )
    assert res["skill_used"] == "ProgressSyncSkill"
    assert "BV1HARMONY01" in res["reply"] or "248" in res["reply"] or "04:08" in res["reply"]


@pytest.mark.asyncio
async def test_celia_skill_strict_tenant_isolation(db_session):
    # Bob (50002) 查询 Alice (50001) 的私有课程视频片段，绝不能越权召回
    res = await execute_celia_skill(
        db=db_session,
        query="查一下递归终止条件在视频哪一秒讲的",
        owner_mid=50002,
        session_id="sess_b",
    )
    assert res["citations"] == []
