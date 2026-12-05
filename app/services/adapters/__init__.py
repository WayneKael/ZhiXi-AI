"""多平台 SourceAdapter 插件注册表与路由器 (T32.1)"""
from __future__ import annotations

from app.services.adapters.article import ArticleAdapter
from app.services.adapters.base import BaseSourceAdapter, JumpTarget, MediaRef, NormalizedSegment
from app.services.adapters.bilibili import BilibiliAdapter
from app.services.adapters.document import DocumentAdapter, HardwareCaptureAdapter

ADAPTERS: list[BaseSourceAdapter] = [
    BilibiliAdapter(),
    HardwareCaptureAdapter(),
    DocumentAdapter(),
    ArticleAdapter(),
]


def resolve_adapter(raw_input: str) -> BaseSourceAdapter:
    for adapter in ADAPTERS:
        if adapter.can_handle(raw_input):
            return adapter
    return DocumentAdapter()


__all__ = [
    "ADAPTERS",
    "ArticleAdapter",
    "BaseSourceAdapter",
    "BilibiliAdapter",
    "DocumentAdapter",
    "HardwareCaptureAdapter",
    "JumpTarget",
    "MediaRef",
    "NormalizedSegment",
    "resolve_adapter",
]
