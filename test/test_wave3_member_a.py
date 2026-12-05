"""
知析 ZhiXi v3.0 — 成员 A 模块三（多平台/多模态/三级拒答）+ 模块四（OmniEdu 启发诊断与评测）回归测试

覆盖:
- T32.1: BaseSourceAdapter 插件抽象（Bilibili / Article / Document / HardwareCapture）
- T09.1 / T09.3 / T25.1 / T25.2 (C08): 关键帧 <=12 帧选帧、OBS 15 分钟签名、/media/frame 鉴权与防穿越、SIS 降级本地 ASR
- T10.1: 4 类教学语义边归一化、低置信度 pending 与 POST /tree/edge/{edge_id}/review
- T11.1 / T12.1 (C03): 多模态证据字段与超纲控制题 100% insufficient + evidence=[]
- T13 / T14 / T16.2 (C04/C05/C06): QuestionAttempt 落库、三层启发按序解锁（L1 不漏答案）、提示折算 SRS (5/4/3/1)、变式重测换题干
- T15.1 (C07): 累计 >=2 次未校准失误才出薄弱点诊断卡，单次不乱扣帽子，点击“只是手滑”即时消除
- T17.1: scripts/run_full_benchmark.py 产出客观量化对比报告
"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import get_db
from app.main import app
from app.models import (
    Base,
    Claim,
    Concept,
    KnowledgeEdge,
    KnowledgeNode,
    NodeSegmentLink,
    QuestionAttempt,
    SRSRecord,
    Segment,
    UserSession,
    VideoCache,
)
from app.services.adapters import (
    ArticleAdapter,
    BilibiliAdapter,
    DocumentAdapter,
    HardwareCaptureAdapter,
    resolve_adapter,
)
from app.services.evidence_qa import ask_with_evidence, evaluate_grounding
from app.services.huawei_asr_ocr import multimodal_service, select_keyframe_timestamps
from app.services.huawei_obs import HuaweiOBSService


@pytest_asyncio.fixture
async def db_session(tmp_path):
    db_file = tmp_path / "test_wave3.db"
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
            UserSession(session_id="sess_a", bili_mid=30001, bili_uname="Alice", is_valid=True),
            UserSession(session_id="sess_b", bili_mid=30002, bili_uname="Bob", is_valid=True),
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
# T32.1: 多平台 SourceAdapter 插件抽象
# =====================================================================

@pytest.mark.asyncio
async def test_t32_1_multi_platform_source_adapters():
    assert isinstance(resolve_adapter("https://www.bilibili.com/video/BV1DS0001ALG"), BilibiliAdapter)
    assert isinstance(resolve_adapter("https://zhuanlan.zhihu.com/p/123456"), ArticleAdapter)
    assert isinstance(resolve_adapter("slides_dp.pdf"), DocumentAdapter)
    assert isinstance(resolve_adapter("hw://desk-buddy/capture/001"), HardwareCaptureAdapter)

    bili = BilibiliAdapter()
    b_ref = bili.parse_ref("https://www.bilibili.com/video/BV1DS0001ALG", page_cid=100101)
    b_segs = await bili.extract_segments(b_ref, {"segments": [{"start_time": 45, "end_time": 90, "raw_text": "递归终止条件讲解"}]})
    b_jump = bili.build_jump_target(b_ref, start_time=45)
    assert len(b_segs) == 1 and b_jump.embed_action == "seek" and b_jump.start_time == 45

    art = ArticleAdapter()
    a_ref = art.parse_ref("https://zhuanlan.zhihu.com/p/998877")
    a_segs = await art.extract_segments(a_ref, {"text": "第一段介绍动态规划最优子结构。\n\n第二段讲解重叠子问题缓存。"})
    assert len(a_segs) == 2 and art.build_jump_target(a_ref, start_time=1).embed_action == "scroll_anchor"

    doc = DocumentAdapter()
    d_ref = doc.parse_ref("lecture_dp.pdf")
    d_segs = await doc.extract_segments(d_ref, {"pages": ["第1页 状态转移方程", "第2页 滚动数组倒序遍历"]})
    assert len(d_segs) == 2 and doc.build_jump_target(d_ref, start_time=2).embed_action == "page_jump"


# =====================================================================
# T09 / T25 (C08): 关键帧抽帧上限、OBS 签名、/media/frame 鉴权、SIS 降级
# =====================================================================

@pytest.mark.asyncio
async def test_t09_t25_obs_media_frame_and_sis_fallback(client: AsyncClient, db_session: AsyncSession, tmp_path, monkeypatch):
    # 单视频抽帧严格 <= 12 帧
    segs = [{"start_time": i * 20, "raw_text": "如图看这行代码公式推导"} for i in range(30)]
    ts_list = select_keyframe_timestamps(segs, duration_sec=600, max_frames=12)
    assert 1 <= len(ts_list) <= 12

    # OBS 15 分钟签名 URL 测试
    obs = HuaweiOBSService(local_root=str(tmp_path / "frames"))
    monkeypatch.setattr(settings, "huawei_obs_ak", "LIVE_HUAWEI_OBS_AK_123456")
    monkeypatch.setattr(settings, "huawei_obs_sk", "LIVE_HUAWEI_OBS_SK_987654")
    monkeypatch.setattr(settings, "huawei_obs_endpoint", "obs.cn-north-4.myhuaweicloud.com")
    monkeypatch.setattr(settings, "huawei_obs_bucket", "zhixi-private-frames")
    signed = obs.generate_presigned_url("frames/BV1DS/001.jpg", expires_in=900)
    assert "Signature=" in signed and "Expires=" in signed and "zhixi-private-frames.obs.cn-north-4.myhuaweicloud.com" in signed

    # 切回未配置 OBS，测试 /media/frame/{segment_id} 鉴权与路径穿越防护
    monkeypatch.setattr(settings, "huawei_obs_ak", "")
    monkeypatch.setattr(settings, "huawei_obs_sk", "")
    seg_ok = Segment(
        video_bvid="BV1FRAME",
        segment_index=0,
        start_time=10.0,
        end_time=40.0,
        raw_text="板书公式",
        modality_type="ocr_frame",
        frame_url="BV1FRAME/frame_10.jpg",
        session_id="sess_a",
        owner_mid=30001,
    )
    seg_bad = Segment(
        video_bvid="BV1FRAME",
        segment_index=1,
        start_time=40.0,
        end_time=70.0,
        raw_text="恶意路径",
        modality_type="ocr_frame",
        frame_url="../../etc/passwd",
        session_id="sess_a",
        owner_mid=30001,
    )
    db_session.add_all([seg_ok, seg_bad])
    await db_session.commit()

    assert (await client.get(f"/media/frame/{seg_ok.id}")).status_code == 401
    assert (await client.get(f"/media/frame/{seg_ok.id}?session_id=sess_b")).status_code == 404
    r_ok = await client.get(f"/media/frame/{seg_ok.id}?session_id=sess_a")
    assert r_ok.status_code == 200 and r_ok.json()["expires_in"] == 900
    assert (await client.get(f"/media/frame/{seg_bad.id}?session_id=sess_a")).status_code == 400

    # SIS 未配置时无缝降级本地 ASR
    res_asr = await multimodal_service.transcribe_with_fallback(
        tmp_path / "dummy.wav",
        local_asr_fn=lambda _p: "本地离线转写结果文本",
    )
    assert res_asr["provider"] == "local_asr" and "本地离线" in res_asr["text"]


# =====================================================================
# T10.1: 4 类教学语义边与人工确认/剔除
# =====================================================================

@pytest.mark.asyncio
async def test_t10_1_semantic_edge_review(client: AsyncClient, db_session: AsyncSession):
    edge = KnowledgeEdge(
        source_node_id=1,
        target_node_id=2,
        relation_type="prerequisite_of",
        confidence=0.62,
        review_status="pending",
        evidence_segment_id=10,
        evidence_video_bvid="BV1DS0001ALG",
        session_id="sess_a",
        owner_mid=30001,
    )
    db_session.add(edge)
    await db_session.commit()

    # 跨用户不可篡改
    assert (await client.post(f"/tree/edge/{edge.id}/review?action=reject&session_id=sess_b")).status_code == 404

    r = await client.post(f"/tree/edge/{edge.id}/review?action=confirm&session_id=sess_a")
    assert r.status_code == 200
    body = r.json()
    assert body["relation_type"] == "prerequisite"
    assert body["review_status"] == "confirmed"


# =====================================================================
# T12.1 (C03): 超纲问题 100% insufficient 且 evidence=[]
# =====================================================================

@pytest.mark.asyncio
async def test_t12_1_out_of_scope_refusal_grounding_guard(db_session: AsyncSession):
    c = Concept(
        session_id="sess_a",
        owner_mid=30001,
        name="二分查找",
        normalized_name="二分查找",
        definition="在单调区间上将搜索范围减半的高效算法",
        video_bvid="BV1DS0002ALG",
    )
    db_session.add(c)
    await db_session.flush()
    db_session.add(
        Claim(
            session_id="sess_a",
            owner_mid=30001,
            concept_id=c.id,
            statement="二分查找的前提是搜索区间具备单调性，时间复杂度为 O(log n)",
            video_bvid="BV1DS0002ALG",
            start_time=80.0,
            end_time=165.0,
            raw_text="二分查找的前提是搜索区间具备单调性，时间复杂度为 O(log n)",
        )
    )
    await db_session.commit()

    with patch("app.services.evidence_qa.RAGService") as mock_rag:
        mock_rag.return_value.search.return_value = []
        oos_1 = await ask_with_evidence(
            db_session,
            "请根据当前课程视频解释量子纠缠的贝尔不等式实验步骤。",
            session_id="sess_a",
            owner_mid=30001,
        )
        oos_2 = await ask_with_evidence(
            db_session,
            "视频中提到的宋代青瓷窑口烧制温度区间是多少？",
            session_id="sess_a",
            owner_mid=30001,
        )
    assert oos_1["grounding_status"] == "insufficient" and oos_1["evidence"] == []
    assert oos_2["grounding_status"] == "insufficient" and oos_2["evidence"] == []

    # 资料内确证题判定为 grounded
    g_status, g_items = evaluate_grounding(
        "二分查找的前提和时间复杂度是什么？",
        [{"ref": 1, "concept": "二分查找", "claim": "二分查找的前提是单调性，时间复杂度 O(log n)", "text": "二分查找单调性 O(log n)"}],
    )
    assert g_status == "grounded" and len(g_items) == 1


# =====================================================================
# T13 / T14 / T15.1 / T16.2 (C04-C07): OmniEdu 完整启发、诊断、手滑纠偏、变式重测闭环
# =====================================================================

@pytest.mark.asyncio
async def test_t13_to_t16_omniedu_hints_diagnosis_and_variant_loop(client: AsyncClient, db_session: AsyncSession):
    # 准备 4 个高质量概念 + 原片补学 Segment + 前置依赖边
    nodes = [
        KnowledgeNode(
            node_type="concept", name="递归与调用栈", normalized_name="递归与调用栈",
            definition="函数直接或间接调用自身并依赖调用栈保存上下文帧且必须具备终止条件。",
            difficulty=2, confidence=0.92, source_count=3, review_status="approved",
            session_id="sess_a", owner_mid=30001,
        ),
        KnowledgeNode(
            node_type="concept", name="二分查找算法", normalized_name="二分查找算法",
            definition="在满足单调性的区间上通过中点比较不断将搜索范围减半的对数级算法。",
            difficulty=2, confidence=0.92, source_count=3, review_status="approved",
            session_id="sess_a", owner_mid=30001,
        ),
        KnowledgeNode(
            node_type="concept", name="深度优先算法", normalized_name="深度优先算法",
            definition="沿着树或图的分支尽可能深入探索并在遇阻后回溯的遍历策略。",
            difficulty=3, confidence=0.92, source_count=3, review_status="approved",
            session_id="sess_a", owner_mid=30001,
        ),
        KnowledgeNode(
            node_type="concept", name="动态规划算法", normalized_name="动态规划算法",
            definition="利用最优子结构与重叠子问题通过状态转移方程缓存子问题解的方法。",
            difficulty=4, confidence=0.92, source_count=3, review_status="approved",
            session_id="sess_a", owner_mid=30001,
        ),
    ]
    db_session.add_all(nodes)
    await db_session.flush()
    target_node = nodes[3]  # 动态规划算法
    prereq_node = nodes[0]  # 递归与调用栈

    seg = Segment(
        video_bvid="BV1DS0004ALG",
        page_cid=100401,
        segment_index=0,
        start_time=130.0,
        end_time=225.0,
        raw_text="动态规划适用于同时满足最优子结构与重叠子问题的优化问题。",
        cleaned_text="动态规划适用于同时满足最优子结构与重叠子问题的优化问题。",
        modality_type="subtitle",
        session_id="sess_a",
        owner_mid=30001,
    )
    db_session.add(seg)
    await db_session.flush()
    db_session.add(NodeSegmentLink(node_id=target_node.id, segment_id=seg.id, video_bvid="BV1DS0004ALG", session_id="sess_a", owner_mid=30001))
    db_session.add(KnowledgeEdge(source_node_id=prereq_node.id, target_node_id=target_node.id, relation_type="prerequisite", confidence=0.9, review_status="confirmed", session_id="sess_a", owner_mid=30001))
    # 置一条今日到期的 SRS 记录以验证答对后推进复习日期
    db_session.add(SRSRecord(session_id="sess_a", node_id=target_node.id, next_review_date=datetime.utcnow() - timedelta(hours=2)))
    await db_session.commit()

    # 1) 抽取指定考点题目
    r_c1 = await client.get(f"/game/challenge?session_id=sess_a&target_node_id={target_node.id}")
    assert r_c1.status_code == 200
    c1 = r_c1.json()
    cid1 = c1["challenge_id"]
    stem1 = c1["stem"]

    # 2) T14.1: 未解锁 L1 直接请求 L3 -> 400
    r_skip = await client.post("/game/hint", json={"session_id": "sess_a", "challenge_id": cid1, "level": 3})
    assert r_skip.status_code == 400

    # 按序解锁 L1 -> L2 -> L3
    r_h1 = await client.post("/game/hint", json={"session_id": "sess_a", "challenge_id": cid1, "level": 1})
    assert r_h1.status_code == 200 and r_h1.json()["max_level_used"] == 1
    r_h2 = await client.post("/game/hint", json={"session_id": "sess_a", "challenge_id": cid1, "level": 2})
    assert r_h2.status_code == 200
    assert r_h2.json()["linked_node_name"] == "递归与调用栈"
    assert r_h2.json()["linked_segment"]["bvid"] == "BV1DS0004ALG"
    assert r_h2.json()["linked_segment"]["start_time"] == 130

    # 3) 故意答错第 1 次（校验落库 QuestionAttempt、返回 remediation_segment 与 error_type，且 1 次失误不出诊断卡）
    wrong_opt1 = next(k for k, v in c1["option_labels"].items() if "最优子结构" not in v)
    r_a1 = await client.post(
        "/game/answer",
        json={"session_id": "sess_a", "challenge_id": cid1, "answer": wrong_opt1, "duration_ms": 5000},
    )
    assert r_a1.status_code == 200
    a1 = r_a1.json()
    assert a1["is_correct"] is False
    assert a1["srs_quality"] == 1
    assert a1["error_type"] in ("prerequisite_gap", "concept_confusion", "boundary_omission")
    assert a1["remediation_segment"]["bvid"] == "BV1DS0004ALG"

    # T15.1: 仅答错 1 题 -> 诊断列表必须为空
    d1 = await client.get("/profile/diagnosis?session_id=sess_a")
    assert d1.status_code == 200 and d1.json()["items"] == []

    # 4) T16.2: 同考点变式再练（带 exclude_challenge_id 必须换题干）
    r_c2 = await client.get(
        f"/game/challenge?session_id=sess_a&target_node_id={target_node.id}&exclude_challenge_id={cid1}"
    )
    assert r_c2.status_code == 200
    c2 = r_c2.json()
    assert c2["stem"] != stem1
    cid2 = c2["challenge_id"]

    # 故意再错第 2 次 -> 触发薄弱点归因诊断卡（含 2 条依据流水）
    wrong_opt2 = next(k for k, v in c2["option_labels"].items() if "最优子结构" not in v)
    await client.post(
        "/game/answer",
        json={"session_id": "sess_a", "challenge_id": cid2, "answer": wrong_opt2, "duration_ms": 4200},
    )
    d2 = await client.get("/profile/diagnosis?session_id=sess_a")
    assert d2.status_code == 200
    diag_items = d2.json()["items"]
    assert len(diag_items) == 1
    assert diag_items[0]["target_node_id"] == target_node.id
    assert diag_items[0]["error_count"] == 2
    assert len(diag_items[0]["supporting_attempts"]) == 2

    # T15.1: 点击“只是手滑”校准 -> 诊断卡立即消除
    fb = await client.post(
        f"/profile/diagnosis/{target_node.id}/feedback",
        json={"session_id": "sess_a", "action": "careless"},
    )
    assert fb.status_code == 200 and fb.json()["calibrated_attempts"] == 2
    d3 = await client.get("/profile/diagnosis?session_id=sess_a")
    assert d3.json()["items"] == []

    # 5) T14.2: 解锁 L2 提示后答对变式题 -> srs_quality 折算为 3，且推进 SRS 到期日
    r_c3 = await client.get(
        f"/game/challenge?session_id=sess_a&target_node_id={target_node.id}&exclude_challenge_id={cid2}"
    )
    c3 = r_c3.json()
    cid3 = c3["challenge_id"]
    await client.post("/game/hint", json={"session_id": "sess_a", "challenge_id": cid3, "level": 1})
    await client.post("/game/hint", json={"session_id": "sess_a", "challenge_id": cid3, "level": 2})
    correct_opt3 = next(k for k, v in c3["option_labels"].items() if "最优子结构" in v)
    r_a3 = await client.post(
        "/game/answer",
        json={"session_id": "sess_a", "challenge_id": cid3, "answer": correct_opt3, "duration_ms": 6000},
    )
    assert r_a3.status_code == 200
    a3 = r_a3.json()
    assert a3["is_correct"] is True
    assert a3["hint_level_used"] == 2
    assert a3["srs_quality"] == 3
    assert a3["srs_updated"] is True

    # 核验 question_attempts 共写入 3 条
    att_cnt = await db_session.scalar(
        select(func.count()).select_from(QuestionAttempt).where(QuestionAttempt.owner_mid == 30001)
    )
    assert att_cnt == 3


# =====================================================================
# T17.1: 量化对比评测脚本可复现运行
# =====================================================================

def test_t17_1_run_full_benchmark_produces_valid_gains():
    from scripts.run_full_benchmark import run_benchmark

    report = run_benchmark(provider="mock")
    base = report["baseline_subtitle_only"]
    opt = report["zhixi_multimodal_grounding_guard"]
    assert opt["recall_at_3"] >= base["recall_at_3"]
    assert opt["out_of_scope_refusal_accuracy"] == 1.0
    assert base["out_of_scope_refusal_accuracy"] == 0.0
    assert report["deltas"]["out_of_scope_refusal_gain"] == 1.0
