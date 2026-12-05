"""
知析 ZhiXi v3.0 — 多平台内容源统一抽象基类 (T32.1)

消除后端对单一 B 站 bvid 的硬编码耦合，统一承载 B 站、知乎/小红书图文、
本地 PDF/PPT/Markdown 课件及下一阶段桌面硬件拍题输入。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class MediaRef:
    source_type: str  # bilibili | article | document | hardware_capture
    source_id: str
    page_cid: Optional[int] = None
    url: Optional[str] = None


@dataclass
class NormalizedSegment:
    segment_index: int
    raw_text: str
    modality_type: str = "subtitle"  # subtitle | asr | ocr_frame | slide_doc
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    page_cid: Optional[int] = None
    frame_url: Optional[str] = None
    ocr_confidence: Optional[float] = None
    confidence: float = 0.9


@dataclass
class JumpTarget:
    source_type: str
    source_id: str
    page_cid: Optional[int] = None
    start_time: Optional[int] = None
    url: Optional[str] = None
    embed_action: str = "seek"  # seek | scroll_anchor | page_jump
    extra: dict[str, Any] = field(default_factory=dict)


class BaseSourceAdapter(ABC):
    """多平台内容适配器抽象基类"""

    source_type: str = "generic"

    @abstractmethod
    def can_handle(self, raw_input: str) -> bool:
        """判断是否能够处理给定链接、标识或文件路径"""

    @abstractmethod
    def parse_ref(self, raw_input: str, page_cid: Optional[int] = None) -> MediaRef:
        """将原始输入规范化为统一 MediaRef"""

    @abstractmethod
    async def fetch_metadata(self, ref: MediaRef) -> dict[str, Any]:
        """获取标准化的来源元信息"""

    @abstractmethod
    async def extract_segments(self, ref: MediaRef, raw_payload: Optional[dict[str, Any]] = None) -> list[NormalizedSegment]:
        """抽取标准化的多模态证据片段列表"""

    @abstractmethod
    def build_jump_target(
        self,
        ref: MediaRef,
        start_time: Optional[float] = None,
        anchor: Optional[str] = None,
    ) -> JumpTarget:
        """生成面向页内播放器、外链或 /embed 嵌入视图的统一跳转指令"""
