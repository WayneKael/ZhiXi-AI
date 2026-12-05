"""B站视频与合集多 P 适配器 (T32.1)"""
from __future__ import annotations

import re
from typing import Any, Optional

from app.services.adapters.base import BaseSourceAdapter, JumpTarget, MediaRef, NormalizedSegment

_BVID_RE = re.compile(r"(BV[0-9A-Za-z]{10})")


class BilibiliAdapter(BaseSourceAdapter):
    source_type = "bilibili"

    def can_handle(self, raw_input: str) -> bool:
        s = (raw_input or "").strip()
        return bool(_BVID_RE.search(s)) or "bilibili.com" in s.lower() or "b23.tv" in s.lower()

    def parse_ref(self, raw_input: str, page_cid: Optional[int] = None) -> MediaRef:
        m = _BVID_RE.search(raw_input or "")
        bvid = m.group(1) if m else (raw_input or "").strip()
        return MediaRef(
            source_type=self.source_type,
            source_id=bvid,
            page_cid=page_cid,
            url=f"https://www.bilibili.com/video/{bvid}",
        )

    async def fetch_metadata(self, ref: MediaRef) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_id": ref.source_id,
            "page_cid": ref.page_cid,
            "url": ref.url or f"https://www.bilibili.com/video/{ref.source_id}",
        }

    async def extract_segments(
        self,
        ref: MediaRef,
        raw_payload: Optional[dict[str, Any]] = None,
    ) -> list[NormalizedSegment]:
        items = (raw_payload or {}).get("segments") or []
        out: list[NormalizedSegment] = []
        for idx, item in enumerate(items):
            text = (item.get("raw_text") or item.get("text") or "").strip()
            if not text:
                continue
            out.append(
                NormalizedSegment(
                    segment_index=int(item.get("segment_index", idx)),
                    raw_text=text,
                    modality_type=item.get("modality_type") or item.get("source_type") or "subtitle",
                    start_time=item.get("start_time"),
                    end_time=item.get("end_time"),
                    page_cid=item.get("page_cid", ref.page_cid),
                    frame_url=item.get("frame_url"),
                    ocr_confidence=item.get("ocr_confidence"),
                    confidence=float(item.get("confidence", 0.9)),
                )
            )
        return out

    def build_jump_target(
        self,
        ref: MediaRef,
        start_time: Optional[float] = None,
        anchor: Optional[str] = None,
    ) -> JumpTarget:
        sec = int(start_time) if start_time is not None else 0
        url = f"https://www.bilibili.com/video/{ref.source_id}"
        if sec > 0:
            url += f"?t={sec}"
        return JumpTarget(
            source_type=self.source_type,
            source_id=ref.source_id,
            page_cid=ref.page_cid,
            start_time=sec,
            url=url,
            embed_action="seek",
        )
