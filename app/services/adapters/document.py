"""本地 PDF / PPT / Markdown 课件文档适配器 + 下一阶段硬件拍题占位适配器 (T32.1)"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Optional

from app.services.adapters.base import BaseSourceAdapter, JumpTarget, MediaRef, NormalizedSegment


class DocumentAdapter(BaseSourceAdapter):
    source_type = "document"
    _EXTS = (".pdf", ".ppt", ".pptx", ".md", ".txt")

    def can_handle(self, raw_input: str) -> bool:
        s = (raw_input or "").strip().lower()
        return any(s.endswith(ext) for ext in self._EXTS) or s.startswith("doc:")

    def parse_ref(self, raw_input: str, page_cid: Optional[int] = None) -> MediaRef:
        cleaned = (raw_input or "").strip()
        name = Path(cleaned.replace("doc:", "")).name or "document"
        digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:10]
        return MediaRef(
            source_type=self.source_type,
            source_id=f"doc_{digest}",
            page_cid=page_cid,
            url=name,
        )

    async def fetch_metadata(self, ref: MediaRef) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_id": ref.source_id,
            "title": ref.url or ref.source_id,
        }

    async def extract_segments(
        self,
        ref: MediaRef,
        raw_payload: Optional[dict[str, Any]] = None,
    ) -> list[NormalizedSegment]:
        pages = (raw_payload or {}).get("pages")
        if isinstance(pages, list) and pages:
            out: list[NormalizedSegment] = []
            for idx, page_text in enumerate(pages, start=1):
                txt = str(page_text or "").strip()
                if txt:
                    out.append(
                        NormalizedSegment(
                            segment_index=idx - 1,
                            raw_text=txt,
                            modality_type="slide_doc",
                            start_time=float(idx),
                            end_time=float(idx),
                            page_cid=idx,
                            confidence=0.95,
                        )
                    )
            return out

        text = ((raw_payload or {}).get("text") or "").strip()
        if not text:
            return []
        chunks = [c.strip() for c in re.split(r"\n{2,}|---+", text) if c.strip()]
        return [
            NormalizedSegment(
                segment_index=idx,
                raw_text=chunk,
                modality_type="slide_doc",
                start_time=float(idx + 1),
                end_time=float(idx + 1),
                page_cid=idx + 1,
                confidence=0.95,
            )
            for idx, chunk in enumerate(chunks)
        ]

    def build_jump_target(
        self,
        ref: MediaRef,
        start_time: Optional[float] = None,
        anchor: Optional[str] = None,
    ) -> JumpTarget:
        page_num = int(start_time) if start_time is not None else (ref.page_cid or 1)
        return JumpTarget(
            source_type=self.source_type,
            source_id=ref.source_id,
            page_cid=page_num,
            start_time=page_num,
            url=ref.url,
            embed_action="page_jump",
            extra={"page": page_num},
        )


class HardwareCaptureAdapter(BaseSourceAdapter):
    """下一阶段桌面实体伴学硬件拍题/板书采集预留适配器（与 C11 软硬同源架构对齐）"""

    source_type = "hardware_capture"

    def can_handle(self, raw_input: str) -> bool:
        return (raw_input or "").strip().lower().startswith("hw://")

    def parse_ref(self, raw_input: str, page_cid: Optional[int] = None) -> MediaRef:
        cleaned = (raw_input or "").strip()
        digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:10]
        return MediaRef(source_type=self.source_type, source_id=f"hw_{digest}", page_cid=page_cid, url=cleaned)

    async def fetch_metadata(self, ref: MediaRef) -> dict[str, Any]:
        return {"source_type": self.source_type, "source_id": ref.source_id, "status": "reserved_for_hardware"}

    async def extract_segments(
        self,
        ref: MediaRef,
        raw_payload: Optional[dict[str, Any]] = None,
    ) -> list[NormalizedSegment]:
        ocr_text = ((raw_payload or {}).get("ocr_text") or "").strip()
        if not ocr_text:
            return []
        return [
            NormalizedSegment(
                segment_index=0,
                raw_text=ocr_text,
                modality_type="ocr_frame",
                frame_url=(raw_payload or {}).get("frame_url"),
                ocr_confidence=float((raw_payload or {}).get("ocr_confidence", 0.9)),
            )
        ]

    def build_jump_target(
        self,
        ref: MediaRef,
        start_time: Optional[float] = None,
        anchor: Optional[str] = None,
    ) -> JumpTarget:
        return JumpTarget(
            source_type=self.source_type,
            source_id=ref.source_id,
            url=ref.url,
            embed_action="scroll_anchor",
        )
