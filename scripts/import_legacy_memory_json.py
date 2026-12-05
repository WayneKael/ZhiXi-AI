"""
知析 ZhiXi v3.0 — 历史单文件 memory_graph.json 一次性只读导入工具 (T30.1)

用途：
  将旧版本遗留的 ./data/memory_graph.json 一次性幂等导入 SQLAlchemy 数据库表
  (memory_nodes / memory_edges)，便于彻底消除运行期本地单文件 JSON 依赖且不丢失存量演示数据。

用法：
  python scripts/import_legacy_memory_json.py --input ./data/memory_graph.json --owner-mid 0
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from app.database import get_db_context, init_db  # noqa: E402
from app.models import MemoryEdge, MemoryNode  # noqa: E402


async def import_legacy_memory_json(
    json_path: Path,
    owner_mid: int = 0,
    session_id: str = "demo_session",
) -> dict:
    if not json_path.exists():
        return {"imported_nodes": 0, "imported_edges": 0, "skipped_nodes": 0, "status": "file_not_found"}

    raw = json.loads(json_path.read_text(encoding="utf-8-sig"))
    nodes_data = raw.get("nodes") or []
    edges_data = raw.get("links") or raw.get("edges") or []

    await init_db()
    imported_nodes = 0
    skipped_nodes = 0
    imported_edges = 0
    old_to_new_id: dict[str, int] = {}

    async with get_db_context() as db:
        for item in nodes_data:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            norm = str(item.get("normalized_name") or name).strip().lower()
            existing = (
                await db.execute(
                    select(MemoryNode).where(
                        MemoryNode.owner_mid == owner_mid,
                        MemoryNode.normalized_name == norm,
                    )
                )
            ).scalars().first()
            if existing is not None:
                old_to_new_id[str(item.get("id"))] = existing.id
                skipped_nodes += 1
                continue

            node = MemoryNode(
                owner_mid=owner_mid,
                session_id=session_id,
                memory_type=str(item.get("memory_type") or "semantic"),
                memory_layer=str(item.get("memory_layer") or "short_term"),
                name=name,
                normalized_name=norm,
                definition=str(item.get("definition") or ""),
                content=str(item.get("content") or item.get("definition") or ""),
                base_strength=float(item.get("base_strength") or 0.5),
                stability=float(item.get("stability") or 1.0),
                recall_count=int(item.get("recall_count") or 0),
                confidence=float(item.get("confidence") or 0.5),
                source_count=int(item.get("source_count") or 1),
                difficulty=int(item.get("difficulty") or 1),
                knowledge_node_id=item.get("knowledge_node_id"),
                evidence_json=item.get("evidence_json") or [],
            )
            db.add(node)
            await db.flush()
            old_to_new_id[str(item.get("id"))] = node.id
            imported_nodes += 1

        for edge in edges_data:
            if not isinstance(edge, dict):
                continue
            src = old_to_new_id.get(str(edge.get("source")))
            tgt = old_to_new_id.get(str(edge.get("target")))
            if not src or not tgt or src == tgt:
                continue
            rel = str(edge.get("relation_type") or "related_to")
            exists = (
                await db.execute(
                    select(MemoryEdge).where(
                        MemoryEdge.owner_mid == owner_mid,
                        MemoryEdge.source_id == src,
                        MemoryEdge.target_id == tgt,
                        MemoryEdge.relation_type == rel,
                    )
                )
            ).scalars().first()
            if exists is not None:
                continue
            db.add(
                MemoryEdge(
                    owner_mid=owner_mid,
                    session_id=session_id,
                    source_id=src,
                    target_id=tgt,
                    relation_type=rel,
                    weight=float(edge.get("weight") or 1.0),
                    confidence=float(edge.get("confidence") or 0.5),
                )
            )
            imported_edges += 1

        await db.commit()

    return {
        "imported_nodes": imported_nodes,
        "skipped_nodes": skipped_nodes,
        "imported_edges": imported_edges,
        "status": "ok",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import legacy memory_graph.json into SQL DB (one-time)")
    parser.add_argument("--input", default="./data/memory_graph.json", help="Legacy JSON path")
    parser.add_argument("--owner-mid", type=int, default=0, help="Target owner_mid (0 for demo_session)")
    parser.add_argument("--session-id", default="demo_session", help="Target session_id")
    args = parser.parse_args()

    result = asyncio.run(
        import_legacy_memory_json(
            json_path=Path(args.input),
            owner_mid=args.owner_mid,
            session_id=args.session_id,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
