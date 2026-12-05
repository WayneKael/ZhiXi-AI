"""
BiliMind 知识树学习导航系统

主应用入口
"""
# ChromaDB requires sqlite3 >= 3.35.0; Rocky Linux 9 ships 3.34.1
# Use pysqlite3-binary as drop-in replacement when available
try:
    import pysqlite3
    import sys as _sys
    _sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

from contextlib import asynccontextmanager
import shutil
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys

from app.config import settings, ensure_directories
from app.database import init_db
from app.routers import auth, favorites, knowledge, chat, collection
from app.routers import tree
from app.routers import search
from app.routers import learning_path
from app.routers import game
from app.routers import srs
from app.routers import compile
from app.routers import evidence
from app.routers import organizer
from app.routers import tts
from app.routers import memory
from app.routers import agent  # Jingyu: 知识智能体
from app.routers import profile  # Jingyu: 学生画像
from app.routers import sync  # v3.0: 多端历史/断点/偏好同步 (C10)
from app.routers import harmony_cloud_a2a  # v3.0: 小艺云 A2A 四生命周期标准接口 (C09)
from app.routers import buddy_ws  # v3.0: 软硬同源 BuddyEvent 通道 (C11)
from app.routers import media  # v3.0: 关键帧受控预览与 OBS 15 分钟签名 (C08)


# 配置日志
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="DEBUG" if settings.debug else "INFO"
)
logger.add(
    "logs/app.log",
    rotation="10 MB",
    retention="7 days",
    level="DEBUG"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    logger.info("知析 ZhiXi 知识树学习导航系统启动中...")
    ensure_directories()
    await init_db()
    logger.info("数据库初始化完成")
    
    yield
    
    # 关闭时
    logger.info("应用关闭")


# 创建 FastAPI 应用
app = FastAPI(
    title="知析 ZhiXi — 个人视频知识导航系统",
    description="""
## 项目简介

基于 B站收藏视频自动构建的个人知识树与学习导航系统。

### 核心功能

- **知识树** - 自动从视频内容抽取知识点并构建知识树
- **节点详情** - 查看知识点定义、前置/后续、相关视频片段
- **视频详情** - 查看视频知识点时间线，可追溯到具体秒数
- **学习路径** - 基于图结构推荐学习顺序
- **知识问答** - 基于知识图谱 + 向量检索的辅助问答
- **收藏夹同步** - B站扫码登录，自动同步收藏夹内容

### 技术栈

- FastAPI + LangChain + ChromaDB + networkx
- B站 API (非官方)
    """,
    version="0.3.0",
    lifespan=lifespan
)


# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 注册路由
app.include_router(auth.router)
app.include_router(favorites.router)
app.include_router(knowledge.router)
app.include_router(chat.router)
app.include_router(tree.router)
app.include_router(search.router)
app.include_router(learning_path.router)
app.include_router(game.router)
app.include_router(srs.router)
app.include_router(compile.router)
app.include_router(evidence.router)
app.include_router(collection.router)
app.include_router(organizer.router)
app.include_router(tts.router)
app.include_router(memory.router)
app.include_router(agent.router)   # Jingyu: 知识智能体
app.include_router(profile.router)  # Jingyu: 学生画像
app.include_router(profile.diagnosis_router)  # v3.0: /profile/diagnosis (C07)
app.include_router(sync.router)
app.include_router(harmony_cloud_a2a.router)
app.include_router(buddy_ws.router)
app.include_router(media.router)


@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "知析 ZhiXi — 个人视频知识导航系统",
        "version": "0.3.0",
        "docs": "/docs",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


@app.get("/system/capabilities")
async def system_capabilities():
    """全栈与华为云能力预检只读接口 (T05.1 / C01)

    仅返回各能力布尔就绪状态与缺失提示，严禁泄露任何密钥前后缀字符。
    """
    from app.services.llm_provider import (
        get_provider_name,
        is_llm_configured,
        is_valid_secret,
    )

    llm_ready = is_llm_configured()
    llm_provider = get_provider_name()

    db_url = (settings.database_url or "").strip().lower()
    rds_ready = (
        any(db_url.startswith(prefix) for prefix in ("postgresql", "mysql"))
        and "placeholder" not in db_url
        and "changeme" not in db_url
    )

    redis_url = (settings.redis_url or "").strip()
    redis_ready = (
        redis_url.startswith(("redis://", "rediss://"))
        and is_valid_secret(redis_url)
    )

    iam_ready = is_valid_secret(settings.huawei_obs_ak) and is_valid_secret(settings.huawei_obs_sk)
    obs_ready = (
        iam_ready
        and bool((settings.huawei_obs_endpoint or "").strip())
        and bool((settings.huawei_obs_bucket or "").strip())
    )
    ocr_ready = (
        iam_ready
        and bool((settings.huawei_ocr_project_id or "").strip())
        and bool((settings.huawei_ocr_endpoint or "").strip())
    )
    sis_ready = (
        iam_ready
        and bool((settings.huawei_sis_project_id or "").strip())
        and bool((settings.huawei_sis_endpoint or "").strip())
    )
    celia_a2a_ready = is_valid_secret(settings.harmony_agent_bearer_token)
    ffmpeg_ready = shutil.which("ffmpeg") is not None
    demo_ready = bool(getattr(settings, "demo_mode_enabled", True))

    missing_hints: list[str] = []
    if not llm_ready:
        missing_hints.append("未检测到可用大模型密钥，当前处于只读演示浏览模式（请在 .env 配置有效 LLM 密钥）")
    if not rds_ready:
        missing_hints.append("未配置华为云 RDS 连接串，当前使用本地 SQLite 持久化")
    if not redis_ready:
        missing_hints.append("未配置 Redis 连接串，当前使用本地进程 TTL 状态存储")
    if not obs_ready:
        missing_hints.append("未配置华为云 OBS 私有桶，关键帧与快照将回退本地目录")
    if not ocr_ready:
        missing_hints.append("未配置华为云 OCR，关键帧板书/代码识别暂未启用")
    if not sis_ready:
        missing_hints.append("未配置华为云 SIS，无字幕视频将优先回退本地 ASR")
    if not celia_a2a_ready:
        missing_hints.append("未配置小艺云 A2A Bearer 鉴权令牌")
    if not ffmpeg_ready:
        missing_hints.append("未检测到系统 ffmpeg，本地抽帧与音频转码不可用")

    return {
        "llm_ready": llm_ready,
        "llm_provider": llm_provider,
        "rds_ready": rds_ready,
        "redis_ready": redis_ready,
        "obs_ready": obs_ready,
        "ocr_ready": ocr_ready,
        "sis_ready": sis_ready,
        "celia_a2a_ready": celia_a2a_ready,
        "ffmpeg_ready": ffmpeg_ready,
        "demo_ready": demo_ready,
        "missing_hints": missing_hints,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug
    )

