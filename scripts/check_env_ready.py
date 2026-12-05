"""
知析 ZhiXi v3.0 — 全栈与华为云 9 组件环境配置预检工具 (T23 / T24 / T25)

功能：
1. 检查 .env 关键凭据有效性（自动拦截占位符，绝不打印任何明文密钥或前后缀）
2. 实测 DATABASE_URL 连通性（SQLite / 华为云 RDS PostgreSQL / MySQL）
3. 实测 REDIS_URL 连通性（华为云 DCS Redis PING，未配时提示本地内存降级）
4. 检查华为云 MaaS / OBS / OCR / SIS / 小艺云 A2A Bearer Token 与 ffmpeg 就绪状态
5. 支持 --gen-bearer-token 生成高强度随机 HARMONY_AGENT_BEARER_TOKEN

用法：
  python scripts/check_env_ready.py
  python scripts/check_env_ready.py --json
  python scripts/check_env_ready.py --strict-cloud
  python scripts/check_env_ready.py --gen-bearer-token
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import secrets
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def _probe_database() -> dict[str, Any]:
    from sqlalchemy import text
    from app.config import settings
    from app.database import build_async_engine

    db_url = (settings.database_url or "").strip()
    low = db_url.lower()
    if low.startswith("postgresql"):
        dialect = "postgresql"
    elif low.startswith("mysql"):
        dialect = "mysql"
    elif low.startswith("sqlite"):
        dialect = "sqlite"
    else:
        dialect = "unknown"
    is_rds = dialect in ("postgresql", "mysql") and "placeholder" not in low and "changeme" not in low
    engine = None
    try:
        engine = build_async_engine(db_url, debug=False)
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"ok": True, "dialect": dialect, "is_rds": is_rds, "detail": f"{dialect} connection ok"}
    except Exception as e:
        return {"ok": False, "dialect": dialect, "is_rds": is_rds, "detail": f"{type(e).__name__}: {e}"}
    finally:
        if engine is not None:
            await engine.dispose()


async def _probe_redis() -> dict[str, Any]:
    from app.config import settings
    from app.services.llm_provider import is_valid_secret

    redis_url = (settings.redis_url or "").strip()
    if not redis_url or not redis_url.startswith(("redis://", "rediss://")) or not is_valid_secret(redis_url):
        return {"ok": False, "configured": False, "detail": "未配置 REDIS_URL，将自动降级为单进程内存态"}
    try:
        import redis.asyncio as aioredis  # type: ignore
    except ImportError:
        return {"ok": False, "configured": True, "detail": "缺少 redis 依赖包，请执行 pip install redis"}

    client = None
    try:
        client = aioredis.from_url(redis_url, socket_connect_timeout=3, socket_timeout=3)
        pong = await client.ping()
        return {"ok": bool(pong), "configured": True, "detail": "Redis PING ok" if pong else "Redis PING failed"}
    except Exception as e:
        return {"ok": False, "configured": True, "detail": f"{type(e).__name__}: {e}"}
    finally:
        if client is not None:
            await client.aclose()


async def collect_env_report(probe_network: bool = True) -> dict[str, Any]:
    from app.config import settings
    from app.services.huawei_asr_ocr import multimodal_service
    from app.services.huawei_obs import obs_service
    from app.services.llm_provider import get_provider_name, is_llm_configured, is_valid_secret

    llm_ready = is_llm_configured()
    llm_provider = get_provider_name()
    celia_ready = is_valid_secret(settings.harmony_agent_bearer_token)
    ffmpeg_ready = shutil.which("ffmpeg") is not None

    db_probe = await _probe_database() if probe_network else {"ok": True, "dialect": "skipped", "is_rds": False, "detail": "skipped"}
    redis_probe = await _probe_redis() if probe_network else {"ok": False, "configured": False, "detail": "skipped"}

    capabilities = {
        "llm_ready": llm_ready,
        "llm_provider": llm_provider,
        "db_connected": db_probe["ok"],
        "db_dialect": db_probe["dialect"],
        "rds_ready": bool(db_probe["ok"] and db_probe["is_rds"]),
        "redis_ready": bool(redis_probe["ok"]),
        "obs_ready": obs_service.is_ready,
        "ocr_ready": multimodal_service.ocr_ready,
        "sis_ready": multimodal_service.sis_ready,
        "celia_a2a_ready": celia_ready,
        "ffmpeg_ready": ffmpeg_ready,
        "demo_ready": bool(settings.demo_mode_enabled),
    }

    missing_hints: list[str] = []
    if not llm_ready:
        missing_hints.append("请配置有效的大模型密钥（推荐设置 LLM_PROVIDER=maas 与 HUAWEI_MAAS_API_KEY）")
    if not capabilities["rds_ready"]:
        missing_hints.append("当前使用本地 SQLite；生产环境请将 DATABASE_URL 指向华为云 RDS (postgresql+asyncpg:// 或 mysql+aiomysql://)")
    if not capabilities["redis_ready"]:
        missing_hints.append("未连通 DCS Redis；多实例/重启续态请配置有效 REDIS_URL")
    if not capabilities["obs_ready"]:
        missing_hints.append("未配置华为云 OBS 私有桶凭据（HUAWEI_OBS_AK/SK/ENDPOINT/BUCKET），关键帧将使用本地目录回退")
    if not capabilities["ocr_ready"]:
        missing_hints.append("未配置华为云 OCR（HUAWEI_OCR_PROJECT_ID/ENDPOINT），板书/代码帧识别未启用")
    if not capabilities["sis_ready"]:
        missing_hints.append("未配置华为云 SIS（HUAWEI_SIS_PROJECT_ID/ENDPOINT），无字幕视频将降级本地 ASR")
    if not celia_ready:
        missing_hints.append("未配置 HARMONY_AGENT_BEARER_TOKEN（可执行 python scripts/check_env_ready.py --gen-bearer-token 生成）")
    if not ffmpeg_ready:
        missing_hints.append("系统 PATH 未检测到 ffmpeg，智能关键帧抽帧与本地音频转码将被跳过")

    return {
        "capabilities": capabilities,
        "probes": {
            "database": db_probe,
            "redis": redis_probe,
        },
        "missing_hints": missing_hints,
        "core_ready": bool(db_probe["ok"]),
        "cloud_all_ready": all([
            capabilities["llm_ready"],
            capabilities["rds_ready"],
            capabilities["redis_ready"],
            capabilities["obs_ready"],
            capabilities["celia_a2a_ready"],
        ]),
    }


def generate_bearer_token() -> str:
    return f"zhixi_celia_{secrets.token_urlsafe(32)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check ZhiXi v3.0 environment and Huawei Cloud readiness")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--strict-cloud", action="store_true", help="Exit 1 unless all core Huawei Cloud services are ready")
    parser.add_argument("--skip-network", action="store_true", help="Skip live DB/Redis connection probes")
    parser.add_argument("--gen-bearer-token", action="store_true", help="Generate a secure random HARMONY_AGENT_BEARER_TOKEN")
    args = parser.parse_args()

    if args.gen_bearer_token:
        print(generate_bearer_token())
        return 0

    report = asyncio.run(collect_env_report(probe_network=not args.skip_network))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        caps = report["capabilities"]
        print("=== 知析 ZhiXi v3.0 环境与华为云能力预检 ===")
        for key, val in caps.items():
            mark = "OK  " if val else "MISS"
            print(f"  [{mark}] {key}: {val}")
        print(f"  [DB  ] {report['probes']['database']['detail']}")
        print(f"  [DCS ] {report['probes']['redis']['detail']}")
        if report["missing_hints"]:
            print("\n待补齐项:")
            for hint in report["missing_hints"]:
                print(f"  - {hint}")
        else:
            print("\n全部云端与本地能力已就绪！")

    if args.strict_cloud and not report["cloud_all_ready"]:
        return 1
    return 0 if report["core_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
