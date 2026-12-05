"""
知析 ZhiXi v3.0 — 华为小艺开放平台「云 A2A」公网/本地四生命周期一键压测脚本 (T26.3 / C09)

在把公网 HTTPS 回调 URL 填进小艺开放平台“小映”控制台前，先用本脚本完整实测：
1. GET  /harmony-agent/agent-card & /skills
2. 未携带 Bearer Token 拦截返回 401
3. POST /harmony-agent/cloud-a2a/init
4. POST /harmony-agent/cloud-a2a/chat（同步 3 轮跨技能问答 + stream=true SSE 流式问答），并校验每轮延迟 < 5000ms
5. POST /harmony-agent/cloud-a2a/clear-context
6. POST /harmony-agent/cloud-a2a/terminate

用法：
  python scripts/probe_celia_a2a.py --base-url https://60-205-202-111.sslip.io --token <你的BearerToken>
  python scripts/probe_celia_a2a.py --base-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE_QUERIES = [
    "查一下递归终止条件在视频哪一秒讲的？",
    "今天我有哪些知识点需要复习？",
    "我上次视频看到哪里了？查一下最近学习断点进度",
]


async def run_celia_probe(
    client: httpx.AsyncClient,
    token: str,
    session_id: str = "demo_session",
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []

    def record(name: str, ok: bool, latency_ms: float, detail: str = ""):
        steps.append({
            "step": name,
            "ok": ok,
            "latency_ms": round(latency_ms, 1),
            "detail": detail,
        })

    # 1) Agent Card & Skills
    t0 = time.perf_counter()
    r_card = await client.get("/harmony-agent/agent-card")
    r_skills = await client.get("/harmony-agent/skills")
    record(
        "manifest_agent_card_and_skills",
        r_card.status_code == 200 and r_skills.status_code == 200 and r_skills.json().get("count", 0) >= 4,
        (time.perf_counter() - t0) * 1000,
        f"card={r_card.status_code}, skills={r_skills.json().get('count') if r_skills.status_code == 200 else r_skills.status_code}",
    )

    # 2) Unauthorized guard
    t0 = time.perf_counter()
    r_unauth = await client.post("/harmony-agent/cloud-a2a/init", json={"session_id": session_id})
    record(
        "auth_reject_without_bearer",
        r_unauth.status_code == 401,
        (time.perf_counter() - t0) * 1000,
        f"status={r_unauth.status_code}",
    )

    headers = {"Authorization": f"Bearer {token}"}

    # 3) Init
    t0 = time.perf_counter()
    r_init = await client.post(
        "/harmony-agent/cloud-a2a/init",
        headers=headers,
        json={"session_id": session_id, "user_id": "celia_probe_user"},
    )
    conv_id = r_init.json().get("conversation_id", "") if r_init.status_code == 200 else ""
    record(
        "cloud_a2a_init",
        r_init.status_code == 200 and bool(conv_id),
        (time.perf_counter() - t0) * 1000,
        f"status={r_init.status_code}, conv_id={conv_id}",
    )

    if not conv_id:
        return {"passed": False, "steps": steps}

    # 4) 3-turn cross-skill sync chat
    for idx, q in enumerate(SAMPLE_QUERIES, start=1):
        t0 = time.perf_counter()
        r_chat = await client.post(
            "/harmony-agent/cloud-a2a/chat",
            headers=headers,
            json={"conversation_id": conv_id, "query": q, "stream": False},
        )
        ms = (time.perf_counter() - t0) * 1000
        body = r_chat.json() if r_chat.status_code == 200 else {}
        record(
            f"cloud_a2a_chat_turn_{idx}",
            r_chat.status_code == 200 and bool(body.get("reply")) and ms < 5000,
            ms,
            f"skill={body.get('skill_used')}, citations={len(body.get('citations') or [])}",
        )

    # 5) SSE stream chat
    t0 = time.perf_counter()
    r_sse = await client.post(
        "/harmony-agent/cloud-a2a/chat",
        headers=headers,
        json={"conversation_id": conv_id, "query": SAMPLE_QUERIES[0], "stream": True},
    )
    ms = (time.perf_counter() - t0) * 1000
    sse_text = r_sse.text if r_sse.status_code == 200 else ""
    record(
        "cloud_a2a_chat_sse_stream",
        r_sse.status_code == 200 and "data: [DONE]" in sse_text and '"event": "completed"' in sse_text,
        ms,
        f"status={r_sse.status_code}, bytes={len(sse_text)}",
    )

    # 6) Clear context
    t0 = time.perf_counter()
    r_clr = await client.post(
        "/harmony-agent/cloud-a2a/clear-context",
        headers=headers,
        json={"conversation_id": conv_id},
    )
    record(
        "cloud_a2a_clear_context",
        r_clr.status_code == 200 and r_clr.json().get("turn_count") == 0,
        (time.perf_counter() - t0) * 1000,
        f"status={r_clr.status_code}",
    )

    # 7) Terminate
    t0 = time.perf_counter()
    r_term = await client.post(
        "/harmony-agent/cloud-a2a/terminate",
        headers=headers,
        json={"conversation_id": conv_id},
    )
    record(
        "cloud_a2a_terminate",
        r_term.status_code == 200 and r_term.json().get("status") == "terminated",
        (time.perf_counter() - t0) * 1000,
        f"status={r_term.status_code}",
    )

    passed = all(s["ok"] for s in steps)
    return {"passed": passed, "steps": steps}


async def _run_cli(base_url: str, token: str, session_id: str, insecure: bool) -> dict[str, Any]:
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=20.0,
        verify=not insecure,
        trust_env=False,
    ) as client:
        return await run_celia_probe(client, token=token, session_id=session_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Huawei Celia Cloud A2A 4-lifecycle endpoints")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target server base URL (e.g. https://60-205-202-111.sslip.io)")
    parser.add_argument("--token", default="", help="Bearer token (defaults to HARMONY_AGENT_BEARER_TOKEN in env/.env)")
    parser.add_argument("--session-id", default="demo_session", help="ZhiXi session_id bound during init")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification (for temporary testing only)")
    args = parser.parse_args()

    token = args.token.strip() or os.environ.get("HARMONY_AGENT_BEARER_TOKEN", "").strip()
    if not token:
        from app.config import settings
        token = (settings.harmony_agent_bearer_token or "").strip()
    if not token:
        print("ERROR: 请通过 --token 或环境变量 HARMONY_AGENT_BEARER_TOKEN 提供 Bearer 密钥", file=sys.stderr)
        return 2

    report = asyncio.run(_run_cli(args.base_url, token, args.session_id, args.insecure))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
