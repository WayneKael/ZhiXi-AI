"""
知析 ZhiXi v3.0 — 华为云 OCR（板书/公式/代码识别）与 SIS（语音转写双通道）服务 (T09.2 / T25.2)

- 关键帧 OCR：识别课程 PPT/板书公式与代码段，生成 modality_type='ocr_frame' 证据
- SIS 语音转写：无原生 CC 字幕时优先走华为云 SIS，异常或未配置时无缝降级本地离线 ASR
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from loguru import logger

from app.config import settings
from app.services.llm_provider import is_valid_secret

VISUAL_CUE_KEYWORDS = (
    "如图", "看屏幕", "看这行代码", "公式如下", "板书", "PPT", "幻灯片",
    "代码", "推导", "状态转移", "示意图", "表格", "边界条件",
)


def select_keyframe_timestamps(
    segments: list[dict[str, Any]],
    duration_sec: float = 0.0,
    max_frames: int = 12,
    fallback_step_sec: float = 45.0,
) -> list[float]:
    """基于字幕视觉指示词 + 45 秒均匀采样，单视频严格限制不超过 12 帧（控成本与延迟 T09.1）。"""
    picked: list[float] = []
    for seg in segments:
        txt = (seg.get("raw_text") or seg.get("text") or "").strip()
        st = seg.get("start_time")
        if st is None:
            continue
        if any(cue in txt for cue in VISUAL_CUE_KEYWORDS):
            ts = round(float(st), 1)
            if all(abs(ts - prev) >= 15.0 for prev in picked):
                picked.append(ts)
        if len(picked) >= max_frames:
            return sorted(picked)[:max_frames]

    if duration_sec > 0 and len(picked) < max_frames:
        t = fallback_step_sec
        while t < duration_sec and len(picked) < max_frames:
            if all(abs(t - prev) >= 20.0 for prev in picked):
                picked.append(round(t, 1))
            t += fallback_step_sec

    return sorted(picked)[:max_frames]


class HuaweiMultimodalService:
    @property
    def ocr_ready(self) -> bool:
        return (
            is_valid_secret(settings.huawei_obs_ak)
            and is_valid_secret(settings.huawei_obs_sk)
            and bool((settings.huawei_ocr_project_id or "").strip())
            and bool((settings.huawei_ocr_endpoint or "").strip())
        )

    @property
    def sis_ready(self) -> bool:
        return (
            is_valid_secret(settings.huawei_obs_ak)
            and is_valid_secret(settings.huawei_obs_sk)
            and bool((settings.huawei_sis_project_id or "").strip())
            and bool((settings.huawei_sis_endpoint or "").strip())
        )

    async def recognize_keyframe_ocr(
        self,
        image_bytes: bytes,
        iam_token: Optional[str] = None,
    ) -> dict[str, Any]:
        """调用华为云通用文字识别 OCR 提取板书公式与代码段。"""
        if not self.ocr_ready:
            return {"ok": False, "reason": "HUAWEI_OCR_NOT_CONFIGURED", "text": "", "confidence": 0.0}

        endpoint = settings.huawei_ocr_endpoint.strip().rstrip("/")
        project_id = settings.huawei_ocr_project_id.strip()
        url = f"{endpoint}/v2/{project_id}/ocr/general-text"
        payload = {"image": base64.b64encode(image_bytes).decode("ascii")}
        headers = {"Content-Type": "application/json"}
        if iam_token:
            headers["X-Auth-Token"] = iam_token

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            blocks = (data.get("result") or {}).get("words_block_list") or []
            lines = [str(b.get("words") or "").strip() for b in blocks if str(b.get("words") or "").strip()]
            confs = [float(b.get("confidence", 0.0)) for b in blocks if b.get("confidence") is not None]
            avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
            merged = "\n".join(lines).strip()
            return {"ok": bool(merged), "text": merged, "confidence": avg_conf}
        except Exception as e:
            logger.warning(f"Huawei Cloud OCR invoke failed: {e}")
            return {"ok": False, "reason": str(e), "text": "", "confidence": 0.0}

    async def transcribe_with_fallback(
        self,
        audio_path: str | Path,
        local_asr_fn: Optional[Callable[[str | Path], Any]] = None,
        iam_token: Optional[str] = None,
    ) -> dict[str, Any]:
        """双通道语音转写：优先华为云 SIS，异常或未配置时自动降级本地 ASR。"""
        if self.sis_ready:
            try:
                endpoint = settings.huawei_sis_endpoint.strip().rstrip("/")
                project_id = settings.huawei_sis_project_id.strip()
                url = f"{endpoint}/v1/{project_id}/asr/short-audio"
                raw_bytes = Path(audio_path).read_bytes()
                payload = {
                    "config": {"audio_format": "auto", "property": "chinese_16k_general", "add_punc": "yes"},
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                }
                headers = {"Content-Type": "application/json"}
                if iam_token:
                    headers["X-Auth-Token"] = iam_token
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                text = str((data.get("result") or {}).get("text") or "").strip()
                if text:
                    return {"provider": "huawei_sis", "modality_type": "asr", "text": text}
            except Exception as e:
                logger.warning(f"Huawei Cloud SIS failed, falling back to local ASR: {e}")

        if local_asr_fn is not None:
            res = local_asr_fn(audio_path)
            if hasattr(res, "__await__"):
                res = await res
            return {"provider": "local_asr", "modality_type": "asr", "text": str(res or "").strip()}

        return {"provider": "none", "modality_type": "asr", "text": ""}


multimodal_service = HuaweiMultimodalService()
