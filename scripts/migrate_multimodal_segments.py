"""
知析 ZhiXi v3.0 — SQLite 与华为云 RDS (PostgreSQL/MySQL) 双引擎幂等迁移脚本 (T08.2 / T29.2)

用法:
    python scripts/migrate_multimodal_segments.py [--database-url sqlite+aiosqlite:///./data/bilimind.db]

特性:
- 自动创建缺失的新表（compile_jobs / learning_progress / user_preferences 等）
- 通过 SQLAlchemy inspect 动态探测存量表缺失列并执行方言安全 ALTER TABLE
- 存量 segments.modality_type 精确回填保留历史 'asr' 记录（不强覆盖为 'subtitle'）
- 连续重复执行 100% 幂等零报错
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from sqlalchemy import inspect, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.database import build_async_engine
from app.models import Base


def _alter_columns_for_dialect(sync_conn) -> dict[str, list[str]]:
    inspector = inspect(sync_conn)
    dialect = sync_conn.dialect.name.lower()
    json_type = "JSON" if dialect in ("postgresql", "mysql") else "TEXT"

    added: dict[str, list[str]] = {}

    def ensure_columns(table: str, specs: list[tuple[str, str]]) -> None:
        if not inspector.has_table(table):
            return
        existing = {col["name"] for col in inspector.get_columns(table)}
        for col_name, col_ddl in specs:
            if col_name not in existing:
                sync_conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_ddl}"))
                added.setdefault(table, []).append(col_name)

    # T08.1: segments 多模态 5 列（modality_type 先不加硬编码默认值以精确回填历史 asr）
    ensure_columns(
        "segments",
        [
            ("page_cid", "INTEGER"),
            ("modality_type", "VARCHAR(32)"),
            ("frame_url", "VARCHAR(512)"),
            ("ocr_confidence", "FLOAT"),
            ("compiler_version", "VARCHAR(32) DEFAULT 'v2.1-strict'"),
        ],
    )

    # 精确回填历史 segments.modality_type，完整保留历史 'asr'
    if inspector.has_table("segments"):
        sync_conn.execute(
            text(
                "UPDATE segments "
                "SET modality_type = COALESCE(NULLIF(source_type, ''), 'subtitle') "
                "WHERE modality_type IS NULL OR modality_type = ''"
            )
        )
        sync_conn.execute(
            text(
                "UPDATE segments "
                "SET compiler_version = 'v2.1-strict' "
                "WHERE compiler_version IS NULL OR compiler_version = ''"
            )
        )

    # T29.1: conversations & chat_messages 统一三端历史扩展字段
    ensure_columns(
        "conversations",
        [
            ("source_type", "VARCHAR(32) DEFAULT 'bilibili'"),
            ("source_id", "VARCHAR(64)"),
            ("page_cid", "INTEGER"),
        ],
    )
    ensure_columns(
        "chat_messages",
        [
            ("grounding_status", "VARCHAR(32)"),
            ("evidence_json", json_type),
        ],
    )
    ensure_columns(
        "knowledge_edges",
        [
            ("review_status", "VARCHAR(20) DEFAULT 'confirmed'"),
        ],
    )
    if inspector.has_table("knowledge_edges"):
        sync_conn.execute(
            text(
                "UPDATE knowledge_edges "
                "SET review_status = CASE WHEN confidence < 0.7 THEN 'pending' ELSE 'confirmed' END "
                "WHERE review_status IS NULL OR review_status = ''"
            )
        )

    return added


async def run_migration(database_url: str | None = None) -> dict[str, list[str]]:
    url = database_url or settings.database_url
    eng = build_async_engine(url, debug=False)
    try:
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            added = await conn.run_sync(_alter_columns_for_dialect)
        return added
    finally:
        await eng.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Idempotent migration for ZhiXi v3.0 multimodal & history tables")
    parser.add_argument("--database-url", default=None, help="Override DATABASE_URL")
    args = parser.parse_args()

    added = asyncio.run(run_migration(args.database_url))
    print(f"Migration complete (idempotent). Added columns: {added}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
