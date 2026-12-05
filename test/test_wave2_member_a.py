"""
知析 ZhiXi v3.0 — 成员 A 模块二（历史存储与多端同步）+ 云 A2A (C09) + Buddy WS (C11) 回归测试

覆盖:
- T08.2 / T29.2: SQLite/RDS 幂等迁移脚本（连续运行两次零报错，精确保留历史 asr）
- T29.1: /evidence/ask & /evidence/ask/stream 对话 100% 落库与多租户隔离查询
- T29.3: CompileJob 持久化（清空内存 state_store 模拟重启后仍可查回进度与错误码）
- T30.1 / T30.2: MemoryStore 去单文件 memory_graph.json + SRS 复习事件驱动自动增量同步
- T31.1 (C10): /sync/{snapshot, changes, progress, preferences} 断点防倒退与增量游标
- T26.2 (C09): 小艺云 A2A 四生命周期端点 + Bearer 鉴权 + 同步/SSE 流式返回证据
- T19.1 (C11): WS /ws/buddy 实时推送与 HTTP 轮询降级
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import sqlite3
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import get_db
from app.main import app
from app.models import (
    Base,
    Claim,
    Concept,
    KnowledgeNode,
    MemoryNode,
    SRSRecord,
    UserMastery,
    UserSession,
    VideoCache,
)
from app.services.buddy_protocol import buddy_manager
from app.services.memory.store import MemoryStore
from app.services.state_store import state_store


@pytest_asyncio.fixture
async def db_session(tmp_path):
    db_file = tmp_path / "test_wave2.db"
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
            UserSession(session_id="sess_a", bili_mid=20001, bili_uname="Alice", is_valid=True),
            UserSession(session_id="sess_b", bili_mid=20002, bili_uname="Bob", is_valid=True),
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
# T08.2 / T29.2: 双引擎幂等迁移 + 历史 asr 精确回填
# =====================================================================

@pytest.mark.asyncio
async def test_t08_2_idempotent_migration_preserves_asr(tmp_path):
    from scripts.migrate_multimodal_segments import run_migration

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE segments ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "video_bvid VARCHAR(20) NOT NULL, "
        "segment_index INTEGER NOT NULL, "
        "raw_text TEXT NOT NULL, "
        "source_type VARCHAR(20)"
        ")"
    )
    conn.execute(
        "INSERT INTO segments (video_bvid, segment_index, raw_text, source_type) VALUES "
        "('BV1OLD1', 0, '旧语音转写内容', 'asr'), "
        "('BV1OLD1', 1, '旧字幕内容', 'subtitle')"
    )
    conn.commit()
    conn.close()

    url = f"sqlite+aiosqlite:///{db_path}"
    added_1 = await run_migration(url)
    assert "modality_type" in added_1.get("segments", [])
    # 连续第二次执行必须零报错且不重复加列
    added_2 = await run_migration(url)
    assert added_2 == {}

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT source_type, modality_type, compiler_version FROM segments ORDER BY segment_index"
    ).fetchall()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()

    assert rows[0][0] == "asr" and rows[0][1] == "asr"
    assert rows[1][0] == "subtitle" and rows[1][1] == "subtitle"
    assert {"compile_jobs", "learning_progress", "user_preferences"}.issubset(tables)


# =====================================================================
# T29.1 / T29.3: 证据问答历史落库 & 编译任务重启恢复
# =====================================================================

@pytest.mark.asyncio
async def test_t29_1_evidence_ask_history_persistence(client: AsyncClient, db_session: AsyncSession, monkeypatch):
    fake_result = {
        "answer": "递归必须具备终止条件以防栈溢出 [1]。",
        "evidence": [{"ref": 1, "bvid": "BV1DS0001ALG", "video_title": "递归精讲", "start_time": 45, "text": "递归终止条件"}],
        "concept_count": 1,
        "grounding_status": "grounded",
    }
    monkeypatch.setattr("app.routers.evidence.ask_with_evidence", AsyncMock(return_value=fake_result))

    resp = await client.post(
        "/evidence/ask",
        json={"session_id": "sess_a", "question": "递归为什么要终止条件？", "bvid": "BV1DS0001ALG"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["conversation_id"] is not None
    assert body["grounding_status"] == "grounded"

    # 用户 A 可读回完整历史（含 grounding_status 与 evidence）
    h_a = await client.get("/evidence/history?session_id=sess_a&bvid=BV1DS0001ALG")
    assert h_a.status_code == 200
    assert h_a.json()["count"] == 1
    msgs = h_a.json()["items"][0]["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["grounding_status"] == "grounded"
    assert len(msgs[1]["evidence"]) == 1

    # 用户 B 不可见用户 A 问答历史
    h_b = await client.get("/evidence/history?session_id=sess_b")
    assert h_b.status_code == 200
    assert h_b.json()["count"] == 0


@pytest.mark.asyncio
async def test_t29_3_compile_job_survives_memory_restart(client: AsyncClient, db_session: AsyncSession):
    from app.routers.compile import _save_compile_job

    task_id = "job_persist_restart_001"
    await _save_compile_job(
        task_id=task_id,
        owner_mid=20001,
        session_id="sess_a",
        source_id="BV1RESTART",
        status="completed",
        stage="completed",
        progress=1.0,
        message="编译完成",
        db=db_session,
    )

    # 模拟进程重启：清空 state_store 内存缓存
    state_store._memory.clear()

    # 仍应从 CompileJob SQL 表无缝恢复
    r_ok = await client.get(f"/compile/status/{task_id}?session_id=sess_a")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "completed"
    assert r_ok.json()["stage"] == "completed"

    # 跨用户查询必须 404
    r_other = await client.get(f"/compile/status/{task_id}?session_id=sess_b")
    assert r_other.status_code == 404


# =====================================================================
# T30.1 / T30.2: 记忆图谱去单文件 JSON + 事件驱动增量同步
# =====================================================================

@pytest.mark.asyncio
async def test_t30_memory_no_json_and_event_driven_sync(client: AsyncClient, db_session: AsyncSession, tmp_path):
    # T30.1: save_json 不再写入本地单文件
    fake_json = tmp_path / "should_not_exist_memory_graph.json"
    store = MemoryStore(graph_path=str(fake_json))
    store.add_node(1, name="动态规划")
    store.save_json()
    assert not fake_json.exists()

    # T30.2: 提交 SRS 复习后自动增量刷新 MemoryNode 和 UserMastery
    kn = KnowledgeNode(
        node_type="concept",
        name="动态规划状态转移",
        normalized_name="动态规划状态转移",
        definition="利用最优子结构递推求解问题",
        difficulty=3,
        confidence=0.9,
        source_count=2,
        session_id="sess_a",
        owner_mid=20001,
    )
    db_session.add(kn)
    await db_session.commit()

    resp = await client.post(
        "/srs/review",
        json={"session_id": "sess_a", "node_id": kn.id, "quality": 5},
    )
    assert resp.status_code == 200

    mem = (
        await db_session.execute(
            select(MemoryNode).where(
                MemoryNode.owner_mid == 20001,
                MemoryNode.knowledge_node_id == kn.id,
            )
        )
    ).scalar_one_or_none()
    mastery = (
        await db_session.execute(
            select(UserMastery).where(
                UserMastery.session_id == "sess_a",
                UserMastery.concept_id == kn.id,
            )
        )
    ).scalar_one_or_none()

    assert mem is not None
    assert mem.recall_count >= 1
    assert mastery is not None
    assert mastery.mastery_level >= 1


# =====================================================================
# T31.1 (C10): 多端历史、断点与偏好增量同步
# =====================================================================

@pytest.mark.asyncio
async def test_t31_1_sync_snapshot_changes_and_anti_regression(client: AsyncClient, db_session: AsyncSession):
    before_cursor = (datetime.utcnow() - timedelta(seconds=5)).isoformat()

    # 1) 同步用户偏好
    r_pref = await client.put(
        "/sync/preferences",
        json={"session_id": "sess_a", "theme_mode": "matcha_cream", "buddy_muted": True, "dnd_enabled": True},
    )
    assert r_pref.status_code == 200
    assert r_pref.json()["preferences"]["theme_mode"] == "matcha_cream"

    # 2) 上报最新断点 150s
    t_new = datetime.utcnow().isoformat()
    r_p1 = await client.post(
        "/sync/progress",
        json={
            "session_id": "sess_a",
            "source_type": "bilibili",
            "source_id": "BV1DS0001ALG",
            "page_cid": 100101,
            "last_position_sec": 150.0,
            "duration_sec": 480.0,
            "client_updated_at": t_new,
        },
    )
    assert r_p1.status_code == 200
    assert r_p1.json()["ignored"] is False

    # 3) 用更旧时间戳尝试覆盖（防倒退保护）
    t_old = (datetime.utcnow() - timedelta(minutes=10)).isoformat()
    r_stale = await client.post(
        "/sync/progress",
        json={
            "session_id": "sess_a",
            "source_type": "bilibili",
            "source_id": "BV1DS0001ALG",
            "page_cid": 100101,
            "last_position_sec": 12.0,
            "client_updated_at": t_old,
        },
    )
    assert r_stale.status_code == 200
    assert r_stale.json()["ignored"] is True
    assert r_stale.json()["progress"]["last_position_sec"] == 150.0

    # 4) 增量拉取 changes & 全量 snapshot（验证租户隔离）
    r_ch = await client.get(f"/sync/changes?session_id=sess_a&since={before_cursor}")
    assert r_ch.status_code == 200
    assert len(r_ch.json()["progress"]) == 1
    assert r_ch.json()["preferences"]["dnd_enabled"] is True

    r_snap_b = await client.get("/sync/snapshot?session_id=sess_b")
    assert r_snap_b.status_code == 200
    assert r_snap_b.json()["progress"] == []


# =====================================================================
# T26.2 (C09): 小艺开放平台 云 A2A 四生命周期标准端点
# =====================================================================

@pytest.mark.asyncio
async def test_t26_2_celia_cloud_a2a_lifecycle_and_auth(client: AsyncClient, db_session: AsyncSession, monkeypatch):
    token = "celia_live_bearer_token_2026_secret"
    monkeypatch.setattr(settings, "harmony_agent_bearer_token", token)

    # 准备演示用户 (owner_mid=0) 证据数据
    db_session.add(VideoCache(bvid="BV1DS0001ALG", title="递归与分治精讲", duration=480, data_owner_mid=0))
    c = Concept(
        session_id="demo_session",
        owner_mid=0,
        name="递归终止条件",
        normalized_name="递归终止条件",
        definition="防止调用栈溢出的基准条件",
        video_bvid="BV1DS0001ALG",
    )
    db_session.add(c)
    await db_session.flush()
    db_session.add(
        Claim(
            session_id="demo_session",
            owner_mid=0,
            concept_id=c.id,
            statement="缺少可达的递归终止条件会导致栈溢出",
            video_bvid="BV1DS0001ALG",
            start_time=45.0,
            end_time=125.0,
            raw_text="缺少可达的递归终止条件会导致栈溢出",
        )
    )
    await db_session.commit()

    # 缺 Token -> 401；错 Token -> 403
    assert (await client.post("/harmony-agent/cloud-a2a/init", json={})).status_code == 401
    assert (
        await client.post(
            "/harmony-agent/cloud-a2a/init",
            json={},
            headers={"Authorization": "Bearer wrong_token_value"},
        )
    ).status_code == 403

    headers = {"Authorization": f"Bearer {token}"}

    # 1) init
    r_init = await client.post("/harmony-agent/cloud-a2a/init", json={"session_id": "demo_session"}, headers=headers)
    assert r_init.status_code == 200
    conv_id = r_init.json()["conversation_id"]

    # 2) sync chat
    r_chat = await client.post(
        "/harmony-agent/cloud-a2a/chat",
        json={"conversation_id": conv_id, "query": "查一下递归终止条件在视频哪一秒讲的", "stream": False},
        headers=headers,
    )
    assert r_chat.status_code == 200
    chat_body = r_chat.json()
    assert chat_body["skill_used"] == "EvidenceTraceSkill"
    assert len(chat_body["citations"]) == 1
    assert chat_body["citations"][0]["start_time"] == 45

    # 3) SSE stream chat
    r_sse = await client.post(
        "/harmony-agent/cloud-a2a/chat",
        json={"conversation_id": conv_id, "query": "查一下递归终止条件", "stream": True},
        headers=headers,
    )
    assert r_sse.status_code == 200
    assert "text/event-stream" in r_sse.headers["content-type"]
    assert "data: [DONE]" in r_sse.text

    # 4) clear-context
    r_clr = await client.post(
        "/harmony-agent/cloud-a2a/clear-context",
        json={"conversation_id": conv_id},
        headers=headers,
    )
    assert r_clr.status_code == 200
    assert r_clr.json()["turn_count"] == 0

    # 5) terminate
    r_term = await client.post(
        "/harmony-agent/cloud-a2a/terminate",
        json={"conversation_id": conv_id},
        headers=headers,
    )
    assert r_term.status_code == 200
    assert r_term.json()["existed"] is True


# =====================================================================
# T19.1 (C11): 软硬同源 /ws/buddy 推送通道
# =====================================================================

@pytest.mark.asyncio
async def test_t19_1_buddy_ws_and_polling_fallback(client: AsyncClient, db_session: AsyncSession):
    # 触发 BuddyEvent 广播并核验轮询降级
    frame = await buddy_manager.emit_event(
        owner_mid=0,
        event="COMPILE_PROGRESS",
        speech_text="正在提炼课程知识图谱...",
        action_payload={"progress": 0.6},
    )
    assert frame.emotion == "compiling"

    r_latest = await client.get("/ws/buddy/latest?session_id=demo_session")
    assert r_latest.status_code == 200
    assert r_latest.json()["event"]["event"] == "COMPILE_PROGRESS"
    assert r_latest.json()["event"]["led_mode"] == "breathing_mint"

    # WebSocket 握手与实时接收验证（同步 TestClient 测 WS）
    with TestClient(app) as sync_client:
        with sync_client.websocket_connect("/ws/buddy?session_id=demo_session") as ws:
            hello = ws.receive_json()
            assert hello["event"] == "FOCUS_TICK"
            assert hello["action_payload"]["connected"] is True
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["action_payload"]["pong"] is True
