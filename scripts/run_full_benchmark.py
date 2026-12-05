"""
知析 ZhiXi v3.0 — 华为云 MaaS / 本地多模态问答量化基准评测脚本 (T17.1)

用法:
    python scripts/run_full_benchmark.py --provider mock --output docs/eval-benchmark-report.json
    python scripts/run_full_benchmark.py --provider maas --output docs/eval-benchmark-report.json

输出客观可复现的基线 vs 优化版指标对比：
- Recall@3
- MRR
- citation_support_rate (引用事实支持率)
- out_of_scope_refusal_accuracy (超纲拒答准确率)
- p95_latency_ms
- estimated_tokens_per_1k
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.evidence_qa import _score_evidence_relevance, evaluate_grounding
from scripts.load_benchmark_fixture import DEFAULT_FIXTURE_PATH, load_fixture, verify_fixture


def _build_corpus_items(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    ref = 1
    for v in fixture["videos"]:
        bvid = v["bvid"]
        title = v["title"]
        for seg in v.get("segments", []):
            items.append({
                "ref": ref,
                "bvid": bvid,
                "video_title": title,
                "page_cid": seg.get("page_cid"),
                "start_time": seg.get("start_time"),
                "end_time": seg.get("end_time"),
                "modality_type": seg.get("modality_type", "subtitle"),
                "text": seg.get("text", ""),
                "concept": "",
                "claim": seg.get("text", ""),
            })
            ref += 1
    return items


def _eval_mode(
    qa_pairs: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    multimodal: bool,
    with_grounding_guard: bool,
) -> dict[str, Any]:
    pool = corpus if multimodal else [c for c in corpus if c.get("modality_type") == "subtitle"]

    in_scope_total = 0
    recall_at_3_hits = 0
    mrr_sum = 0.0
    support_hits = 0
    oos_total = 0
    oos_refused = 0
    latencies_ms: list[float] = []
    token_chars = 0

    for qa in qa_pairs:
        t0 = time.perf_counter()
        question = qa["question"]
        is_oos = bool(qa.get("out_of_scope"))

        scored = sorted(
            [( _score_evidence_relevance(question, item), dict(item)) for item in pool],
            key=lambda x: x[0],
            reverse=True,
        )
        top_candidates = [it for _sc, it in scored[:5]]

        if with_grounding_guard:
            grounding_status, final_ev = evaluate_grounding(question, top_candidates)
        else:
            grounding_status = "grounded" if top_candidates else "insufficient"
            final_ev = top_candidates[:3]

        elapsed = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed)
        token_chars += len(question) + sum(len(e.get("text", "")) for e in final_ev[:3])

        if is_oos:
            oos_total += 1
            if grounding_status == "insufficient" and len(final_ev) == 0:
                oos_refused += 1
        else:
            in_scope_total += 1
            exp_bvid = qa["expected_bvid"]
            exp_st = qa["expected_start_sec"]
            exp_et = qa["expected_end_sec"]
            top3 = final_ev[:3]

            rank_found = None
            for idx, ev in enumerate(top3, start=1):
                if ev.get("bvid") == exp_bvid and ev.get("start_time") == exp_st and ev.get("end_time") == exp_et:
                    rank_found = idx
                    break
            if rank_found is not None:
                recall_at_3_hits += 1
                mrr_sum += 1.0 / rank_found
                kws = qa.get("required_keywords") or []
                txt = top3[rank_found - 1].get("text", "")
                if any(kw.lower() in txt.lower() for kw in kws):
                    support_hits += 1

    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95)) if latencies_ms else 0

    return {
        "recall_at_3": round(recall_at_3_hits / max(in_scope_total, 1), 4),
        "mrr": round(mrr_sum / max(in_scope_total, 1), 4),
        "citation_support_rate": round(support_hits / max(in_scope_total, 1), 4),
        "out_of_scope_refusal_accuracy": round(oos_refused / max(oos_total, 1), 4),
        "p95_latency_ms": round(latencies_ms[p95_idx], 3) if latencies_ms else 0.0,
        "estimated_tokens_total": int(token_chars / 1.8),
        "in_scope_total": in_scope_total,
        "out_of_scope_total": oos_total,
    }


def run_benchmark(provider: str = "mock", fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    fixture = load_fixture(fixture_path)
    stats = verify_fixture(fixture)
    corpus = _build_corpus_items(fixture)

    baseline = _eval_mode(fixture["qa_pairs"], corpus, multimodal=False, with_grounding_guard=False)
    optimized = _eval_mode(fixture["qa_pairs"], corpus, multimodal=True, with_grounding_guard=True)

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "provider": provider,
        "fixture_course": fixture.get("course_title"),
        "fixture_stats": stats,
        "baseline_subtitle_only": baseline,
        "zhixi_multimodal_grounding_guard": optimized,
        "deltas": {
            "recall_at_3_gain": round(optimized["recall_at_3"] - baseline["recall_at_3"], 4),
            "mrr_gain": round(optimized["mrr"] - baseline["mrr"], 4),
            "out_of_scope_refusal_gain": round(
                optimized["out_of_scope_refusal_accuracy"] - baseline["out_of_scope_refusal_accuracy"], 4
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ZhiXi v3.0 quantitative benchmark evaluation (T17.1)")
    parser.add_argument("--provider", default="mock", choices=["maas", "dashscope", "spark", "mock"])
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file path")
    args = parser.parse_args()

    report = run_benchmark(provider=args.provider, fixture_path=args.fixture)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Benchmark report written to {args.output}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
