"""
知析 ZhiXi v3.0 — 统一状态存储层（Redis 优先，本地内存带 TTL 自动降级）

用于承载：
- 知识对战 challenge_id 服务端答案态（防泄题，默认 TTL 2h）
- 编译任务状态（默认 TTL 24h）
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from loguru import logger

from app.config import settings


class StateStore:
    """异步键值状态存储：配置 REDIS_URL 时走 Redis，否则自动降级到带 TTL 的本地内存字典。"""

    def __init__(self) -> None:
        self._memory: dict[str, tuple[str, float]] = {}
        self._redis = None
        self._redis_checked = False

    async def _get_redis(self):
        if self._redis_checked:
            return self._redis
        self._redis_checked = True
        redis_url = (getattr(settings, "redis_url", "") or "").strip()
        if not redis_url:
            return None
        try:
            import redis.asyncio as aioredis
            client = aioredis.from_url(redis_url, decode_responses=True)
            await client.ping()
            self._redis = client
            logger.info("StateStore connected to Redis")
        except Exception as e:
            logger.warning(f"StateStore Redis unavailable, falling back to in-memory TTL store: {e}")
            self._redis = None
        return self._redis

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_v, exp) in self._memory.items() if exp <= now]
        for k in expired:
            self._memory.pop(k, None)

    async def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int = 7200) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        redis_client = await self._get_redis()
        if redis_client is not None:
            try:
                await redis_client.set(key, payload, ex=ttl_seconds)
                return
            except Exception as e:
                logger.warning(f"Redis set failed for {key}, falling back to memory: {e}")
        self._purge_expired()
        self._memory[key] = (payload, time.monotonic() + max(1, int(ttl_seconds)))

    async def get_json(self, key: str) -> Optional[dict[str, Any]]:
        redis_client = await self._get_redis()
        if redis_client is not None:
            try:
                raw = await redis_client.get(key)
                return json.loads(raw) if raw else None
            except Exception as e:
                logger.warning(f"Redis get failed for {key}, falling back to memory: {e}")
        self._purge_expired()
        entry = self._memory.get(key)
        if not entry:
            return None
        raw, exp = entry
        if exp <= time.monotonic():
            self._memory.pop(key, None)
            return None
        return json.loads(raw)

    async def pop_json(self, key: str) -> Optional[dict[str, Any]]:
        redis_client = await self._get_redis()
        if redis_client is not None:
            try:
                raw = await redis_client.get(key)
                if raw is None:
                    return None
                await redis_client.delete(key)
                return json.loads(raw)
            except Exception as e:
                logger.warning(f"Redis pop failed for {key}, falling back to memory: {e}")
        self._purge_expired()
        entry = self._memory.pop(key, None)
        if not entry:
            return None
        raw, exp = entry
        if exp <= time.monotonic():
            return None
        return json.loads(raw)

    async def delete(self, key: str) -> None:
        redis_client = await self._get_redis()
        if redis_client is not None:
            try:
                await redis_client.delete(key)
            except Exception as e:
                logger.warning(f"Redis delete failed for {key}: {e}")
        self._memory.pop(key, None)


state_store = StateStore()
