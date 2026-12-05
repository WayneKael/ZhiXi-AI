"""
知析 ZhiXi — 统一 LLM Provider 调度层 (T05.1 / T23.2 底座)

支持华为云 ModelArts Studio (maas)、DashScope (通义千问) 和讯飞星火 (spark)，
通过 LLM_PROVIDER 环境变量切换，并提供密钥有效性校验 is_valid_secret。
"""
from __future__ import annotations

import re
from typing import Optional

from openai import AsyncOpenAI, OpenAI

from app.config import settings

_PLACEHOLDER_SUBSTRINGS = (
    "your-key",
    "your_key",
    "your-",
    "your_",
    "sk-xxx",
    "sk-your",
    "changeme",
    "replace-me",
    "replace_me",
    "placeholder",
    "example",
    "dummy",
    "test-key",
    "test_key",
    "fake-key",
    "fake_key",
    "api-key-here",
    "apikey",
    "你的",
    "请填写",
    "待配置",
    "填入",
)

_ONLY_PLACEHOLDER_RE = re.compile(r"^[xX*._\-<>]{3,}$")


def is_valid_secret(val: Optional[str]) -> bool:
    """判断密钥/凭据是否为真实非占位符配置，绝不泄露密钥本身。"""
    if not val or not isinstance(val, str):
        return False
    cleaned = val.strip()
    if len(cleaned) < 6:
        return False
    if (cleaned.startswith("<") and cleaned.endswith(">")) or (
        cleaned.startswith("${") and cleaned.endswith("}")
    ):
        return False
    if _ONLY_PLACEHOLDER_RE.fullmatch(cleaned):
        return False
    lower = cleaned.lower()
    for token in _PLACEHOLDER_SUBSTRINGS:
        if token in lower:
            return False
    return True


def get_llm_config() -> tuple[str, str, str]:
    """
    根据 LLM_PROVIDER 返回 (api_key, base_url, model)。
    """
    provider = (settings.llm_provider or "dashscope").strip().lower()

    if provider == "maas":
        api_key = settings.huawei_maas_api_key
        base_url = settings.huawei_maas_base_url
        model = settings.huawei_maas_model
    elif provider == "spark":
        api_key = settings.spark_api_key or settings.openai_api_key
        base_url = settings.spark_base_url
        model = settings.spark_model
    else:
        api_key = settings.openai_api_key
        base_url = settings.openai_base_url
        model = settings.llm_model

    return api_key, base_url, model


def is_llm_configured() -> bool:
    """检查当前主 LLM Provider 是否已配置有效密钥、端点与模型名。"""
    api_key, base_url, model = get_llm_config()
    return (
        is_valid_secret(api_key)
        and bool((base_url or "").strip())
        and bool((model or "").strip())
    )


def create_async_client(timeout: float = 60.0) -> AsyncOpenAI:
    """创建异步 OpenAI 兼容客户端（用于 extractor / agent / compiler / learning_path）。"""
    api_key, base_url, _model = get_llm_config()
    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def create_client(timeout: float = 60.0) -> OpenAI:
    """创建同步 OpenAI 兼容客户端（用于 chat.py 非流式调用）。"""
    api_key, base_url, _model = get_llm_config()
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def get_model_name() -> str:
    """获取当前 Provider 的模型名。"""
    _api_key, _base_url, model = get_llm_config()
    return model


def get_provider_name() -> str:
    """获取当前 Provider 名称（用于日志/能力预检）。"""
    return (settings.llm_provider or "dashscope").strip().lower()
