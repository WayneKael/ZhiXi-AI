"""
知析 ZhiXi v3.0 — 华为云 OBS 私有桶存储与 15 分钟防盗链签名服务 (T25.1 / HC-05)

安全红线：
- OBS 桶策略必须为 Private（严禁公共读）
- 所有关键帧与快照读取均签发有效期默认 900 秒（15 分钟）的 HMAC-SHA1 临时 URL
- 未配置 OBS 凭据时优雅降级到本地 data/frames 受控目录
"""
from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
import time
from typing import Optional
from urllib.parse import quote, urlparse

import httpx
from loguru import logger

from app.config import settings
from app.services.llm_provider import is_valid_secret


class HuaweiOBSService:
    def __init__(self, local_root: str = "./data/frames") -> None:
        self.local_root = Path(local_root).resolve()
        self.local_root.mkdir(parents=True, exist_ok=True)

    @property
    def is_ready(self) -> bool:
        return (
            is_valid_secret(settings.huawei_obs_ak)
            and is_valid_secret(settings.huawei_obs_sk)
            and bool((settings.huawei_obs_endpoint or "").strip())
            and bool((settings.huawei_obs_bucket or "").strip())
        )

    def _endpoint_host(self) -> tuple[str, str]:
        ep = (settings.huawei_obs_endpoint or "").strip()
        if not ep.startswith(("http://", "https://")):
            ep = f"https://{ep}"
        parsed = urlparse(ep)
        scheme = parsed.scheme or "https"
        host = parsed.netloc or parsed.path
        return scheme, host.rstrip("/")

    def _safe_object_key(self, object_key: str) -> str:
        cleaned = (object_key or "").strip().lstrip("/")
        if not cleaned or ".." in cleaned or "\\" in cleaned:
            raise ValueError(f"Invalid OBS object key: {object_key}")
        return cleaned

    def generate_presigned_url(
        self,
        object_key: str,
        expires_in: int = 900,
        method: str = "GET",
    ) -> str:
        """使用华为云 OBS 标准 HMAC-SHA1 查询参数签名签发限时访问 URL（默认 15 分钟）。"""
        key = self._safe_object_key(object_key)
        if not self.is_ready:
            raise RuntimeError("Huawei OBS is not configured")
        expires = int(time.time()) + max(60, min(int(expires_in), 3600))
        bucket = settings.huawei_obs_bucket.strip()
        canonical_resource = f"/{bucket}/{key}"
        string_to_sign = f"{method.upper()}\n\n\n{expires}\n{canonical_resource}"
        digest = hmac.new(
            settings.huawei_obs_sk.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            hashlib.sha1,
        ).digest()
        signature = quote(base64.b64encode(digest).decode("utf-8"), safe="")
        scheme, host = self._endpoint_host()
        encoded_key = quote(key, safe="/")
        return (
            f"{scheme}://{bucket}.{host}/{encoded_key}"
            f"?AccessKeyId={quote(settings.huawei_obs_ak.strip(), safe='')}"
            f"&Expires={expires}&Signature={signature}"
        )

    async def upload_bytes(
        self,
        object_key: str,
        data: bytes,
        content_type: str = "image/jpeg",
    ) -> dict[str, str]:
        """上传对象至华为云 OBS 私有桶；未配置时自动写入本地受控目录。"""
        key = self._safe_object_key(object_key)
        if not self.is_ready:
            target = (self.local_root / key).resolve()
            if not str(target).startswith(str(self.local_root)):
                raise ValueError("Path traversal blocked")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return {"storage": "local", "object_key": key, "path": str(target)}

        put_url = self.generate_presigned_url(key, expires_in=300, method="PUT")
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.put(put_url, content=data, headers={"Content-Type": content_type})
            resp.raise_for_status()
        logger.info(f"Uploaded object to Huawei OBS private bucket: {key} ({len(data)} bytes)")
        return {"storage": "obs", "object_key": key}

    def resolve_local_path(self, relative_key: str) -> Path:
        key = self._safe_object_key(relative_key)
        target = (self.local_root / key).resolve()
        if not str(target).startswith(str(self.local_root)):
            raise ValueError("Path traversal blocked")
        return target


obs_service = HuaweiOBSService()
