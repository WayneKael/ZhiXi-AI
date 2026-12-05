"""
知析 ZhiXi v3.0 — ChromaDB 向量索引与演示库快照备份/恢复工具 (T25.3)

用法:
    python scripts/sync_vector_store.py --backup [--prefix snapshots/demo]
    python scripts/sync_vector_store.py --restore [--prefix snapshots/demo]
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.services.huawei_obs import obs_service


async def backup_vector_store(prefix: str = "snapshots/chroma_demo") -> dict[str, str]:
    chroma_dir = Path(settings.chroma_persist_directory).resolve()
    chroma_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive_base = Path(tmp) / "chroma_snapshot"
        zip_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=str(chroma_dir)))
        data = zip_path.read_bytes()
    object_key = f"{prefix.strip('/')}/chroma_snapshot.zip"
    return await obs_service.upload_bytes(object_key, data, content_type="application/zip")


def restore_vector_store_local(archive_path: Path, target_dir: Path | None = None) -> Path:
    dest = (target_dir or Path(settings.chroma_persist_directory)).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(archive_path), str(dest))
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Backup or restore ZhiXi ChromaDB vector store snapshot")
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--prefix", default="snapshots/chroma_demo")
    args = parser.parse_args()

    if args.backup:
        res = asyncio.run(backup_vector_store(prefix=args.prefix))
        print(f"Vector store snapshot backed up: {res}")
        return 0

    if args.restore:
        key = f"{args.prefix.strip('/')}/chroma_snapshot.zip"
        if obs_service.is_ready:
            url = obs_service.generate_presigned_url(key, expires_in=300)
            import httpx
            with tempfile.TemporaryDirectory() as tmp:
                local_zip = Path(tmp) / "chroma_snapshot.zip"
                resp = httpx.get(url, timeout=60.0)
                resp.raise_for_status()
                local_zip.write_bytes(resp.content)
                dest = restore_vector_store_local(local_zip)
                print(f"Vector store restored from OBS to {dest}")
                return 0
        local_zip = obs_service.resolve_local_path(key)
        dest = restore_vector_store_local(local_zip)
        print(f"Vector store restored from local snapshot to {dest}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
