"""
知析 ZhiXi v3.0 — 华为云部署框架、环境预检与小艺探活脚本回归测试 (T23 / T24 / T26.3 / T27.2)
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import get_db
from app.main import app
from app.models import Base, Claim, Concept, VideoCache
from app.services.llm_provider import is_valid_secret
from scripts.check_env_ready import collect_env_report, generate_bearer_token
from scripts.probe_celia_a2a import run_celia_probe

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_check_env_ready_report_and_token_generation(tmp_path):
    token = generate_bearer_token()
    assert token.startswith("zhixi_celia_")
    assert len(token) >= 40
    assert is_valid_secret(token) is True

    db_file = tmp_path / "env_probe.db"
    with patch.object(settings, "database_url", f"sqlite+aiosqlite:///{db_file.as_posix()}"), \
         patch.object(settings, "redis_url", ""), \
         patch.object(settings, "harmony_agent_bearer_token", token):
        report = await collect_env_report(probe_network=True)

    assert report["core_ready"] is True
    assert report["capabilities"]["db_connected"] is True
    assert report["capabilities"]["celia_a2a_ready"] is True
    assert report["capabilities"]["redis_ready"] is False
    # 严禁在报告中泄露密钥明文
    assert token not in str(report)


@pytest.mark.asyncio
async def test_probe_celia_a2a_end_to_end_against_asgi(tmp_path):
    db_file = tmp_path / "celia_probe.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with sf() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    try:
        async with sf() as s:
            s.add(VideoCache(bvid="BV1PROBE01", title="递归课程精讲", owner_mid=99, data_owner_mid=0, duration=500))
            c = Concept(session_id="demo_session", owner_mid=0, name="递归终止条件", normalized_name="递归终止条件", definition="防止栈溢出的基础情形")
            s.add(c)
            await s.flush()
            s.add(Claim(session_id="demo_session", owner_mid=0, concept_id=c.id, video_bvid="BV1PROBE01", statement="递归终止条件用于防止栈溢出", start_time=80.0, end_time=110.0, raw_text="递归终止条件"))
            await s.commit()

        token = generate_bearer_token()
        with patch.object(settings, "harmony_agent_bearer_token", token), \
             patch.object(settings, "demo_mode_enabled", True):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                res = await run_celia_probe(client, token=token, session_id="demo_session")

        assert res["passed"] is True, f"Celia probe failed: {res}"
        assert len(res["steps"]) == 9
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


def test_linux_deploy_scripts_and_systemd_units_pure_lf_and_valid():
    linux_files = [
        ROOT / "Caddyfile",
        ROOT / "scripts" / "deploy_cloud.sh",
        ROOT / "scripts" / "healthcheck_cloud.sh",
        ROOT / "scripts" / "systemd" / "zhixi-backend.service",
        ROOT / "scripts" / "systemd" / "zhixi-frontend.service",
        ROOT / "scripts" / "systemd" / "zhixi-healthcheck.service",
        ROOT / "scripts" / "systemd" / "zhixi-healthcheck.timer",
    ]
    for path in linux_files:
        assert path.exists(), f"Missing infra file: {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in Linux infra file {path.name}; must be pure LF!"

    caddy_text = (ROOT / "Caddyfile").read_text(encoding="utf-8")
    for route in ("/harmony-agent/*", "/ws/buddy*", "/media/frame/*", "ZHIXI_SITE_ADDRESS"):
        assert route in caddy_text

    deploy_text = (ROOT / "scripts" / "deploy_cloud.sh").read_text(encoding="utf-8")
    for cmd in ("migrate_multimodal_segments.py", "load_benchmark_fixture.py", "check_env_ready.py", "zhixi-backend.service"):
        assert cmd in deploy_text

    backend_unit = (ROOT / "scripts" / "systemd" / "zhixi-backend.service").read_text(encoding="utf-8")
    assert "Restart=always" in backend_unit
    assert "uvicorn app.main:app" in backend_unit

    timer_unit = (ROOT / "scripts" / "systemd" / "zhixi-healthcheck.timer").read_text(encoding="utf-8")
    assert "OnUnitActiveSec=60s" in timer_unit
