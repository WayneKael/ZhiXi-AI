"""
知析 ZhiXi v3.0 — 数据库管理模块（SQLite WAL + 华为云 RDS PostgreSQL/MySQL 双兼容 T23.4）
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import os

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.models import Base


def is_sqlite_url(url: str) -> bool:
    return (url or "").strip().lower().startswith("sqlite")


def build_async_engine(database_url: str, debug: bool = False):
    """根据连接串方言自动构建异步引擎：SQLite WAL 与 RDS PostgreSQL/MySQL 连接池双兼容。"""
    if is_sqlite_url(database_url):
        os.makedirs("data", exist_ok=True)
        eng = create_async_engine(
            database_url,
            echo=debug,
            future=True,
            connect_args={
                "timeout": 30,
                "check_same_thread": False,
            },
            pool_pre_ping=True,
        )

        @event.listens_for(eng.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

        return eng

    # 华为云 RDS (postgresql+asyncpg:// 或 mysql+aiomysql://)
    return create_async_engine(
        database_url,
        echo=debug,
        future=True,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        pool_recycle=1800,
    )


engine = build_async_engine(settings.database_url, debug=settings.debug)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_db():
    """初始化数据库（创建全部表）"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncSession:
    """获取数据库会话（用于 FastAPI 依赖注入）"""
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()


@asynccontextmanager
async def get_db_context():
    """获取数据库会话（用于上下文管理器）"""
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()
