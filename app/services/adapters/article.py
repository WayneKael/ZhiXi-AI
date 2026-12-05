"""知乎 / 小红书 / 网页专栏图文适配器 (T32.1)"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Optional

from app.services.adapters.base import BaseSourceAdapter, JumpTarget, MediaRef, NormalizedSegment


class ArticleAdapter(BaseSourceAdapter):
    source_type = "article"

    def can_handle(self, raw_input: str) -> bool:
        s = (raw_input or "").strip().lower()
        return any(dom in s for dom in ("zhihu.com", "xiaohongshu.com", "xhslink.com", "http://", "https://"))

    def parse_ref(self, raw_input: str, page_cid: Optional[int] = None) -> MediaRef:
        url = (raw_input or "").strip()
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        prefix = "zhihu" if "zhihu.com" in url.lower() else ("xhs" if "xiaohongshu" in url.lower() else "art")
        return MediaRef(
            source_type=self.source_type,
            source_id=f"{prefix}_{digest}",
            page_cid=page_cid,
            url=url,
        )

    async def fetch_metadata(self, ref: MediaRef) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_id": ref.source_id,
            "url": ref.url or "",
        }

    async def extract_segments(
        self,
        ref: MediaRef,
        raw_payload: Optional[dict[str, Any]] = None,
    ) -> list[NormalizedSegment]:
        text = ((raw_payload or {}).get("text") or (raw_payload or {}).get("content") or "").strip()
        if not text:
            return []
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if len(p.strip()) >= 10]
        if not paragraphs:
            paragraphs = [text]
        return [
            NormalizedSegment(
                segment_index=idx,
                raw_text=para,
                modality_type="slide_doc",
                start_time=float(idx),
                end_time=float(idx + 1),
                confidence=0.92,
            )
            for idx, para in enumerate(paragraphs)
        ]

    def build_jump_target(
        self,
        ref: MediaRef,
        start_time: Optional[float] = None,
        anchor: Optional[str] = None,
    ) -> JumpTarget:
        para_idx = int(start_time) if start_time is not None else 0
        return JumpTarget(
            source_type=self.source_type,
            source_id=ref.source_id,
            start_time=para_idx,
            url=ref.url,
            embed_action="scroll_anchor",
            extra={"paragraph_index": para_idx, "anchor": anchor or f"p-{para_idx}"},
        )
