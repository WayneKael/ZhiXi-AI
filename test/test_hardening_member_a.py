"""
知析 ZhiXi v3.0 — 成员 A 深度加固与边界 Bug 回归测试

覆盖本轮审计修复的高危缺陷与边界场景:
1. GET /compile/result/{bvid} 强制鉴权 + UP主 owner_mid 误过滤修复 + 多模态时间线字段透出
2. /chat/conversations/{id} 跨租户 IDOR 读写删防护 + _get_history_context 防跨租户注入 + 统一 evidence/grounding_status 透出
3. GET /api/profile 强制鉴权 + FavoriteFolder 跨用户隔离 + due_today 时间判定修复
4. GraphStore 兼容 canonical 'prerequisite' 边 + 自动过滤 review_status=='rejected' 边/节点
5. game.py 零模块级可变出题去重全局字典 + 连续出题走 state_store 正常运转
6. POST /evidence/ask/stream 中途流式异常保护（输出 stream_interrupted 且不落库脏 assistant 消息）
7. BuddyEvent 真实业务链路触发（EVIDENCE_INSUFFICIENT / SRS_DUE_LOADED）
"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.database import get_db
from app.main import app
from app.models import (
    Base,
    ChatMessage,
    Conversation,
    FavoriteFolder,
    KnowledgeEdge,
    KnowledgeNode,
    SRSRecord,
    Segment,
    UserSession,
    VideoCache,
)
from app.routers import game as game_router
from app.routers.chat import _get_history_context
from app.services.graph_store import GraphStore
from app.services.state_store import state_store


@pytest_asyncio.fixture
async def db_session(tmp_path):
    db_file = tmp_path / "test_hardening.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    async with session_factory() as session:
        session.add_all([
            UserSession(session_id="sess_a", bili_mid=40001, bili_uname="Alice", is_valid=True),
            UserSession(session_id="sess_b", bili_mid=40002, bili_uname="Bob", is_valid=True),
            UserSession(session_id="sess_c", bili_mid=40003, bili_uname="Carol", is_valid=True),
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


@pytest.mark.asyncio
async def test_compile_result_auth_and_shared_bvid_isolation(client, db_session):
    # VideoCache.owner_mid 是 B站 UP主 ID (999888)，data_owner_mid 是最早入库者 (40001)
    db_session.add(
        VideoCache(
            bvid="BV1SHARED001",
            title="数据结构公开课",
            owner_mid=999888,
            data_owner_mid=40001,
            duration=600,
        )
    )
    # Bob (40002) 也编译了同一共享视频并产出了 OCR 关键帧片段
    db_session.add(
        Segment(
            session_id="sess_b",
            owner_mid=40002,
            video_bvid="BV1SHARED001",
            segment_index=0,
            start_time=12.0,
            end_time=45.0,
            raw_text="递归栈帧与终止条件演示板书",
            cleaned_text="递归栈帧与终止条件演示板书",
            modality_type="ocr",
            frame_url="frames/BV1SHARED001/12.jpg",
            ocr_confidence=0.92,
        )
    )
    await db_session.commit()

    # 1) 匿名/伪造会话必须 401
    r_anon = await client.get("/compile/result/BV1SHARED001")
    assert r_anon.status_code == 401
    r_fake = await client.get("/compile/result/BV1SHARED001", params={"session_id": "invalid_sess"})
    assert r_fake.status_code == 401

    # 2) Carol (40003) 从未编译过该视频，必须 404
    r_carol = await client.get("/compile/result/BV1SHARED001", params={"session_id": "sess_c"})
    assert r_carol.status_code == 404

    # 3) Bob (40002) 拥有自己编译的 Segment，即使 VideoCache.owner_mid 是 UP主 ID 也能正常读取且透出多模态字段
    r_bob = await client.get("/compile/result/BV1SHARED001", params={"session_id": "sess_b"})
    assert r_bob.status_code == 200
    body = r_bob.json()
    assert body["video"]["bvid"] == "BV1SHARED001"
    assert len(body["timeline"]) == 1
    assert body["timeline"][0]["modality_type"] == "ocr"
    assert body["timeline"][0]["frame_url"] == "frames/BV1SHARED001/12.jpg"


@pytest.mark.asyncio
async def test_chat_conversation_idor_and_history_isolation(client, db_session):
    conv_a = Conversation(
        session_id="sess_a",
        owner_mid=40001,
        title="Alice私有学习对话",
        source_type="bilibili",
        source_id="BV1ALICE001",
    )
    db_session.add(conv_a)
    await db_session.flush()
    db_session.add_all([
        ChatMessage(
            conversation_id=conv_a.id,
            session_id="sess_a",
            owner_mid=40001,
            role="user",
            content="秘密考点XY99是什么？",
        ),
        ChatMessage(
            conversation_id=conv_a.id,
            session_id="sess_a",
            owner_mid=40001,
            role="assistant",
            content="答案见课程原片[1]",
            sources_json=[{"ref": 1, "bvid": "BV1ALICE001"}],
            evidence_json=[{"ref": 1, "bvid": "BV1ALICE001", "modality_type": "subtitle"}],
            grounding_status="grounded",
        ),
    ])
    await db_session.commit()

    # 1) 未认证读/删 -> 401
    assert (await client.get(f"/chat/conversations/{conv_a.id}")).status_code == 401
    assert (await client.delete(f"/chat/conversations/{conv_a.id}")).status_code == 401

    # 2) Bob (40002) 越权读/删 Alice 会话 -> 404
    assert (
        await client.get(f"/chat/conversations/{conv_a.id}", params={"session_id": "sess_b"})
    ).status_code == 404
    assert (
        await client.delete(f"/chat/conversations/{conv_a.id}", params={"session_id": "sess_b"})
    ).status_code == 404

    # 3) _get_history_context 严格防跨租户注入
    leaked_history = await _get_history_context(db_session, conv_a.id, owner_mid=40002)
    assert leaked_history == []
    own_history = await _get_history_context(db_session, conv_a.id, owner_mid=40001)
    assert len(own_history) == 2

    # 4) Alice 正常读取并看到统一 evidence / grounding_status 字段
    r_ok = await client.get(f"/chat/conversations/{conv_a.id}", params={"session_id": "sess_a"})
    assert r_ok.status_code == 200
    msgs = r_ok.json()["messages"]
    assert len(msgs) == 2
    assert msgs[1]["grounding_status"] == "grounded"
    assert msgs[1]["evidence"][0]["modality_type"] == "subtitle"


@pytest.mark.asyncio
async def test_profile_strict_auth_and_favorite_folder_isolation(client, db_session):
    n_a = KnowledgeNode(
        owner_mid=40001,
        session_id="sess_a",
        node_type="concept",
        name="动态规划",
        normalized_name="动态规划",
        definition="将问题拆解为重叠子问题并缓存状态转移结果的算法思想。",
    )
    db_session.add(n_a)
    await db_session.flush()
    db_session.add(
        FavoriteFolder(
            session_id="sess_a",
            media_id=12345,
            title="Alice私密考研复习夹",
            media_count=18,
        )
    )
    db_session.add(
        SRSRecord(
            session_id="sess_a",
            node_id=n_a.id,
            easiness_factor=2.5,
            interval_days=7,
            repetitions=2,
            next_review_date=datetime.utcnow() + timedelta(days=5),
        )
    )
    await db_session.commit()

    # 1) 匿名或伪造 session 必须 401，禁止泄漏全局统计
    assert (await client.get("/api/profile")).status_code == 401
    assert (await client.get("/api/profile", params={"session_id": "invalid_xyz"})).status_code == 401

    # 2) Bob 不应看到 Alice 的收藏夹标题
    r_bob = await client.get("/api/profile", params={"session_id": "sess_b"})
    assert r_bob.status_code == 200
    bob_topics = r_bob.json()["dimensions"]["interest"]["detail"]["topics"]
    assert bob_topics == []

    # 3) Alice 的未来 SRS 记录不应计入 due_today
    r_alice = await client.get("/api/profile", params={"session_id": "sess_a"})
    assert r_alice.status_code == 200
    alice_data = r_alice.json()
    assert alice_data["dimensions"]["interest"]["detail"]["topic_count"] == 1
    assert alice_data["dimensions"]["mastery"]["detail"]["total_tracked"] == 1
    assert alice_data["dimensions"]["mastery"]["detail"]["due_today"] == 0


@pytest.mark.asyncio
async def test_graph_store_canonical_prerequisite_and_rejected_edge_filter(db_session):
    n1 = KnowledgeNode(owner_mid=40001, session_id="sess_a", node_type="concept", name="栈", normalized_name="栈")
    n2 = KnowledgeNode(owner_mid=40001, session_id="sess_a", node_type="concept", name="递归", normalized_name="递归")
    n3 = KnowledgeNode(owner_mid=40001, session_id="sess_a", node_type="concept", name="误连噪声", normalized_name="误连噪声")
    db_session.add_all([n1, n2, n3])
    await db_session.flush()

    db_session.add_all([
        KnowledgeEdge(
            owner_mid=40001,
            source_node_id=n1.id,
            target_node_id=n2.id,
            relation_type="prerequisite",
            confidence=0.9,
            review_status="confirmed",
        ),
        KnowledgeEdge(
            owner_mid=40001,
            source_node_id=n2.id,
            target_node_id=n3.id,
            relation_type="prerequisite",
            confidence=0.4,
            review_status="rejected",
        ),
    ])
    await db_session.commit()

    gs = GraphStore()
    await gs.load_from_db(db_session, owner_mid=40001, session_id="sess_a")
    assert [x["id"] for x in gs.get_prerequisites(n2.id)] == [n1.id]
    assert [x["id"] for x in gs.get_successors(n1.id)] == [n2.id]
    # 被人工剔除 (rejected) 的边绝不能进入内存图
    assert gs.get_prerequisites(n3.id) == []
    assert gs.get_successors(n2.id) == []


@pytest.mark.asyncio
async def test_game_state_store_dedup_no_global_dicts(client, db_session):
    # 确认模块级可变全局状态字典已彻底消除
    for forbidden in ("recent_challenge_topics", "recent_challenge_nodes", "recent_challenge_names", "active_challenges"):
        assert not hasattr(game_router, forbidden), f"game.py 不应保留模块级全局字典 {forbidden}"

    concepts = [
        ("二叉树", "每个节点最多拥有两个子节点的有序树形数据结构。"),
        ("哈希表", "通过哈希函数将键直接映射到数组槽位以实现均摊常数查找的结构。"),
        ("优先队列", "每次出队均返回当前集合中优先级最高元素的抽象数据类型。"),
        ("拓扑排序", "对有向无环图的所有顶点排出线性序列使每条有向边起点在前。"),
    ]
    for name, definition in concepts:
        db_session.add(
            KnowledgeNode(
                owner_mid=40001,
                session_id="sess_a",
                node_type="concept",
                name=name,
                normalized_name=name,
                definition=definition,
                confidence=0.92,
                source_count=3,
            )
        )
    await db_session.commit()

    r1 = await client.get("/game/challenge", params={"session_id": "sess_a"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert "correct_option" not in d1
    assert "definition" not in d1["node_a"]

    r2 = await client.get("/game/challenge", params={"session_id": "sess_a"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["challenge_id"] != d1["challenge_id"]

    dedup_state = await state_store.get_json(game_router._recent_store_key(40001))
    assert dedup_state is not None
    assert len(dedup_state.get("nodes") or []) >= 2


@pytest.mark.asyncio
async def test_evidence_stream_interruption_no_empty_assistant_row(client, db_session):
    def broken_gen():
        yield "半截回答"
        raise RuntimeError("模拟上游 LLM 网络中断")

    async def fake_ask_stream(*args, **kwargs):
        return broken_gen()

    with patch("app.routers.evidence.ask_with_evidence_stream", side_effect=fake_ask_stream):
        resp = await client.post(
            "/evidence/ask/stream",
            json={"session_id": "sess_a", "question": "测试流式中断保护"},
        )
    assert resp.status_code == 200
    assert "stream_interrupted" in resp.text

    msgs = (
        await db_session.execute(
            select(ChatMessage).where(ChatMessage.owner_mid == 40001)
        )
    ).scalars().all()
    roles = [m.role for m in msgs]
    assert "user" in roles
    assert "assistant" not in roles


@pytest.mark.asyncio
async def test_buddy_events_emitted_from_evidence_and_srs(client, db_session):
    # 1) 超纲问答触发 EVIDENCE_INSUFFICIENT BuddyEvent
    r_ev = await client.post(
        "/evidence/ask",
        json={"session_id": "sess_a", "question": "请问火星移民船票2030年多少钱？"},
    )
    assert r_ev.status_code == 200
    assert r_ev.json()["grounding_status"] == "insufficient"

    r_latest_1 = await client.get("/ws/buddy/latest", params={"session_id": "sess_a"})
    assert r_latest_1.status_code == 200
    assert r_latest_1.json()["event"]["event"] == "EVIDENCE_INSUFFICIENT"

    # 2) 到期复习队列触发 SRS_DUE_LOADED BuddyEvent
    kn = KnowledgeNode(
        owner_mid=40001,
        session_id="sess_a",
        node_type="concept",
        name="广度优先搜索",
        normalized_name="广度优先搜索",
        definition="借助队列按层次逐层扩展遍历图节点的搜索算法。",
    )
    db_session.add(kn)
    await db_session.flush()
    db_session.add(
        SRSRecord(
            session_id="sess_a",
            node_id=kn.id,
            easiness_factor=2.5,
            interval_days=1,
            repetitions=1,
            next_review_date=datetime.utcnow() - timedelta(hours=2),
        )
    )
    await db_session.commit()

    r_due = await client.get("/srs/due", params={"session_id": "sess_a"})
    assert r_due.status_code == 200
    assert len(r_due.json()) >= 1

    r_latest_2 = await client.get("/ws/buddy/latest", params={"session_id": "sess_a"})
    assert r_latest_2.status_code == 200
    assert r_latest_2.json()["event"]["event"] == "SRS_DUE_LOADED"
