"""
知析 ZhiXi v3.0 — 黄金评测基准集校验与演示库灌入工具 (T01.3)

用法:
    python scripts/load_benchmark_fixture.py --verify
    python scripts/load_benchmark_fixture.py --seed [--session-id demo_session]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_FIXTURE_PATH = PROJECT_ROOT / "test" / "fixtures" / "benchmark_course.json"
VALID_ERROR_TYPES = {
    "prerequisite_gap",
    "concept_confusion",
    "boundary_omission",
    "careless",
}
VALID_GROUNDING = {"grounded", "partial_supplement", "insufficient"}


def load_fixture(path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark fixture not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def verify_fixture(data: dict[str, Any]) -> dict[str, int]:
    errors: list[str] = []

    videos = data.get("videos")
    qa_pairs = data.get("qa_pairs")
    quiz_items = data.get("quiz_items")
    edges = data.get("edges")
    concepts = data.get("concepts")

    if not isinstance(videos, list) or not (3 <= len(videos) <= 5):
        errors.append(f"videos must be a list of length 3-5, got {len(videos) if isinstance(videos, list) else type(videos)}")
        videos = []

    video_map: dict[str, dict[str, Any]] = {}
    cid_map: dict[tuple[str, int], dict[str, Any]] = {}
    has_multi_p = False

    for idx, v in enumerate(videos):
        bvid = str(v.get("bvid") or "").strip()
        if not bvid:
            errors.append(f"videos[{idx}] missing bvid")
            continue
        if bvid in video_map:
            errors.append(f"duplicate bvid: {bvid}")
        video_map[bvid] = v

        pages = v.get("pages")
        if not isinstance(pages, list) or len(pages) < 1:
            errors.append(f"videos[{idx}] ({bvid}) must have >= 1 page")
            continue
        if len(pages) >= 2:
            has_multi_p = True
        for p in pages:
            cid = p.get("cid")
            dur = p.get("duration_sec")
            if not isinstance(cid, int) or cid <= 0:
                errors.append(f"video {bvid} has invalid page cid: {cid}")
            if not isinstance(dur, (int, float)) or dur <= 0:
                errors.append(f"video {bvid} page {cid} has invalid duration_sec: {dur}")
            cid_map[(bvid, cid)] = p

        segments = v.get("segments") or []
        for s_idx, seg in enumerate(segments):
            st = seg.get("start_time")
            et = seg.get("end_time")
            if st is None or et is None or st < 0 or et <= st:
                errors.append(f"video {bvid} segment[{s_idx}] invalid start/end: {st}-{et}")

    if not has_multi_p:
        errors.append("videos must include at least one multi-P video (len(pages) >= 2)")

    # Validate concepts
    concept_names: set[str] = set()
    if not isinstance(concepts, list) or len(concepts) < 5:
        errors.append("concepts must contain at least 5 core concepts")
    else:
        for c in concepts:
            name = str(c.get("name") or "").strip()
            if not name:
                errors.append("concept missing name")
            concept_names.add(name)

    # Validate QA pairs
    out_of_scope_count = 0
    if not isinstance(qa_pairs, list) or len(qa_pairs) != 10:
        errors.append(f"qa_pairs must have length 10, got {len(qa_pairs) if isinstance(qa_pairs, list) else type(qa_pairs)}")
        qa_pairs = []

    for idx, qa in enumerate(qa_pairs):
        q_text = str(qa.get("question") or "").strip()
        if not q_text:
            errors.append(f"qa_pairs[{idx}] missing question")
        grounding = qa.get("expected_grounding")
        if grounding not in VALID_GROUNDING:
            errors.append(f"qa_pairs[{idx}] invalid expected_grounding: {grounding}")
        oos = bool(qa.get("out_of_scope"))
        if oos:
            out_of_scope_count += 1
            if grounding != "insufficient":
                errors.append(f"qa_pairs[{idx}] out_of_scope must have expected_grounding='insufficient'")
        else:
            bvid = qa.get("expected_bvid")
            cid = qa.get("expected_cid")
            st = qa.get("expected_start_sec")
            et = qa.get("expected_end_sec")
            if bvid not in video_map:
                errors.append(f"qa_pairs[{idx}] unknown expected_bvid: {bvid}")
            elif (bvid, cid) not in cid_map:
                errors.append(f"qa_pairs[{idx}] unknown expected_cid {cid} for {bvid}")
            else:
                page_dur = cid_map[(bvid, cid)]["duration_sec"]
                if not isinstance(st, (int, float)) or not isinstance(et, (int, float)) or st < 0 or et <= st or et > page_dur:
                    errors.append(f"qa_pairs[{idx}] invalid time range {st}-{et} (page duration {page_dur})")
            kws = qa.get("required_keywords")
            if not isinstance(kws, list) or len(kws) < 1:
                errors.append(f"qa_pairs[{idx}] in-scope question must specify required_keywords")

    if out_of_scope_count != 2:
        errors.append(f"qa_pairs must have exactly 2 out_of_scope questions, got {out_of_scope_count}")

    # Validate quiz items (5 concepts x 3 variants = 15)
    if not isinstance(quiz_items, list) or len(quiz_items) != 15:
        errors.append(f"quiz_items must have length 15, got {len(quiz_items) if isinstance(quiz_items, list) else type(quiz_items)}")
        quiz_items = []

    quiz_per_concept: dict[str, list[str]] = {}
    for idx, item in enumerate(quiz_items):
        cname = str(item.get("concept") or "").strip()
        if concept_names and cname not in concept_names:
            errors.append(f"quiz_items[{idx}] references unknown concept: {cname}")
        stem = str(item.get("stem") or "").strip()
        if not stem:
            errors.append(f"quiz_items[{idx}] missing stem")
        options = item.get("options") or {}
        if set(options.keys()) != {"A", "B", "C", "D"}:
            errors.append(f"quiz_items[{idx}] options must have keys A, B, C, D")
        correct = item.get("correct_option")
        if correct not in options:
            errors.append(f"quiz_items[{idx}] invalid correct_option: {correct}")
        dmap = item.get("distractor_error_types") or {}
        expected_distractors = {"A", "B", "C", "D"} - {correct}
        if set(dmap.keys()) != expected_distractors:
            errors.append(f"quiz_items[{idx}] distractor_error_types must map all 3 distractors")
        for opt_key, etype in dmap.items():
            if etype not in VALID_ERROR_TYPES:
                errors.append(f"quiz_items[{idx}] invalid error_type '{etype}' for option {opt_key}")
        quiz_per_concept.setdefault(cname, []).append(stem)

    for cname, stems in quiz_per_concept.items():
        if len(stems) != 3:
            errors.append(f"concept '{cname}' should have 3 variant quiz items, got {len(stems)}")
        if len(set(stems)) != len(stems):
            errors.append(f"concept '{cname}' has duplicate quiz stems")

    # Validate prerequisite edges
    if not isinstance(edges, list) or len(edges) != 4:
        errors.append(f"edges must have length 4, got {len(edges) if isinstance(edges, list) else type(edges)}")
        edges = []

    for idx, edge in enumerate(edges):
        src = str(edge.get("source") or "").strip()
        tgt = str(edge.get("target") or "").strip()
        rtype = edge.get("relation_type")
        if src not in concept_names or tgt not in concept_names or src == tgt:
            errors.append(f"edges[{idx}] invalid endpoints: {src} -> {tgt}")
        if rtype != "prerequisite":
            errors.append(f"edges[{idx}] relation_type must be 'prerequisite', got {rtype}")

    if errors:
        raise ValueError("Benchmark fixture validation failed:\n- " + "\n- ".join(errors))

    return {
        "videos": len(videos),
        "qa_pairs": len(qa_pairs),
        "out_of_scope": out_of_scope_count,
        "quiz_items": len(quiz_items),
        "edges": len(edges),
    }


async def seed_fixture_to_db(data: dict[str, Any], session_id: str = "demo_session", owner_mid: int = 0) -> dict[str, int]:
    """一键将基准课程灌入演示库（幂等更新）。"""
    from sqlalchemy import select
    from app.database import init_db, get_db_context
    from app.models import (
        VideoCache,
        UserCollection,
        Segment,
        Concept,
        Claim,
        KnowledgeNode,
        KnowledgeEdge,
        NodeSegmentLink,
    )

    await init_db()
    counts = {"videos": 0, "segments": 0, "concepts": 0, "edges": 0}

    async with get_db_context() as db:
        node_by_name: dict[str, KnowledgeNode] = {}
        first_seg_by_bvid: dict[str, int] = {}

        for v in data["videos"]:
            bvid = v["bvid"]
            vc_res = await db.execute(select(VideoCache).where(VideoCache.bvid == bvid))
            vc = vc_res.scalars().first()
            if not vc:
                vc = VideoCache(
                    bvid=bvid,
                    cid=v["pages"][0]["cid"],
                    source_type=v.get("source_type", "bilibili"),
                    source_url=f"https://www.bilibili.com/video/{bvid}",
                    title=v["title"],
                    owner_name=v.get("owner_name", ""),
                    duration=v.get("duration", 0),
                    content_source="subtitle",
                    is_processed=True,
                    extraction_status="done",
                    session_id=session_id,
                    data_owner_mid=owner_mid,
                    content_category="course" if len(v["pages"]) > 1 else "single_video",
                )
                db.add(vc)
                await db.flush()
            counts["videos"] += 1

            col_res = await db.execute(
                select(UserCollection).where(
                    UserCollection.bvid == bvid,
                    UserCollection.owner_mid == owner_mid,
                )
            )
            if not col_res.scalars().first():
                db.add(
                    UserCollection(
                        bvid=bvid,
                        title=v["title"],
                        owner_mid=owner_mid,
                        session_id=session_id,
                    )
                )

            for seg in v.get("segments", []):
                seg_res = await db.execute(
                    select(Segment).where(
                        Segment.video_bvid == bvid,
                        Segment.segment_index == seg["segment_index"],
                        Segment.owner_mid == owner_mid,
                    )
                )
                seg_row = seg_res.scalars().first()
                if not seg_row:
                    seg_row = Segment(
                        video_bvid=bvid,
                        page_cid=seg.get("page_cid"),
                        segment_index=seg["segment_index"],
                        start_time=float(seg["start_time"]),
                        end_time=float(seg["end_time"]),
                        raw_text=seg["text"],
                        cleaned_text=seg["text"],
                        source_type=seg.get("modality_type", "subtitle"),
                        modality_type=seg.get("modality_type", "subtitle"),
                        frame_url=seg.get("frame_url"),
                        confidence=0.95,
                        extraction_status="done",
                        session_id=session_id,
                        owner_mid=owner_mid,
                    )
                    db.add(seg_row)
                    await db.flush()
                if bvid not in first_seg_by_bvid:
                    first_seg_by_bvid[bvid] = seg_row.id
                counts["segments"] += 1

        for c in data["concepts"]:
            norm = c["name"].strip().lower()
            kn_res = await db.execute(
                select(KnowledgeNode).where(
                    KnowledgeNode.normalized_name == norm,
                    KnowledgeNode.owner_mid == owner_mid,
                )
            )
            kn = kn_res.scalars().first()
            if not kn:
                kn = KnowledgeNode(
                    node_type="concept",
                    name=c["name"],
                    normalized_name=norm,
                    definition=c["definition"],
                    difficulty=c.get("difficulty", 2),
                    confidence=0.92,
                    source_count=2,
                    review_status="approved",
                    session_id=session_id,
                    owner_mid=owner_mid,
                )
                db.add(kn)
                await db.flush()
            node_by_name[c["name"]] = kn

            concept_res = await db.execute(
                select(Concept).where(
                    Concept.normalized_name == norm,
                    Concept.owner_mid == owner_mid,
                )
            )
            concept_row = concept_res.scalars().first()
            if not concept_row:
                concept_row = Concept(
                    session_id=session_id,
                    owner_mid=owner_mid,
                    name=c["name"],
                    normalized_name=norm,
                    definition=c["definition"],
                    difficulty=c.get("difficulty", 2),
                    source_count=2,
                    video_count=1,
                    video_bvid=c["bvid"],
                )
                db.add(concept_row)
                await db.flush()

                seg_id = first_seg_by_bvid.get(c["bvid"])
                db.add(
                    Claim(
                        session_id=session_id,
                        owner_mid=owner_mid,
                        concept_id=concept_row.id,
                        statement=c["definition"],
                        claim_type="definition",
                        confidence=0.92,
                        segment_id=seg_id,
                        video_bvid=c["bvid"],
                        start_time=45.0,
                        end_time=125.0,
                        raw_text=c["definition"],
                    )
                )
                if seg_id:
                    db.add(
                        NodeSegmentLink(
                            node_id=kn.id,
                            segment_id=seg_id,
                            video_bvid=c["bvid"],
                            relation="explains",
                            confidence=0.92,
                            session_id=session_id,
                            owner_mid=owner_mid,
                        )
                    )
            counts["concepts"] += 1

        for edge in data["edges"]:
            src_node = node_by_name.get(edge["source"])
            tgt_node = node_by_name.get(edge["target"])
            if not src_node or not tgt_node:
                continue
            edge_res = await db.execute(
                select(KnowledgeEdge).where(
                    KnowledgeEdge.source_node_id == src_node.id,
                    KnowledgeEdge.target_node_id == tgt_node.id,
                    KnowledgeEdge.owner_mid == owner_mid,
                )
            )
            if not edge_res.scalars().first():
                db.add(
                    KnowledgeEdge(
                        source_node_id=src_node.id,
                        target_node_id=tgt_node.id,
                        relation_type="prerequisite_of",
                        weight=1.0,
                        confidence=edge.get("confidence", 0.9),
                        evidence_segment_id=first_seg_by_bvid.get(edge.get("evidence_bvid", "")),
                        evidence_video_bvid=edge.get("evidence_bvid"),
                        session_id=session_id,
                        owner_mid=owner_mid,
                    )
                )
                counts["edges"] += 1

        await db.commit()

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or seed ZhiXi v3.0 benchmark fixture")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH, help="Path to benchmark_course.json")
    parser.add_argument("--verify", action="store_true", help="Strictly verify benchmark fixture JSON")
    parser.add_argument("--seed", action="store_true", help="Seed benchmark fixture into demo database")
    parser.add_argument("--session-id", default="demo_session", help="Target session_id for seeding")
    parser.add_argument("--owner-mid", type=int, default=0, help="Target owner_mid for seeding")
    args = parser.parse_args()

    if not args.verify and not args.seed:
        args.verify = True

    data = load_fixture(args.fixture)
    stats = verify_fixture(data)

    if args.verify:
        print(
            f"Benchmark valid: videos={stats['videos']}, "
            f"qa_pairs={stats['qa_pairs']} (out_of_scope={stats['out_of_scope']}), "
            f"quiz_items={stats['quiz_items']}, edges={stats['edges']}"
        )

    if args.seed:
        seeded = asyncio.run(seed_fixture_to_db(data, session_id=args.session_id, owner_mid=args.owner_mid))
        print(f"Benchmark seeded: {seeded}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
