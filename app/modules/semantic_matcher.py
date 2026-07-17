"""Semantic-mention matcher. Splits keywords into batches, runs each
batch through the LLM with structured JSON output, then VERIFIES every
evidence quote is a real substring of the transcript. Hallucinated quotes
downgrade `mentioned` to False."""
from __future__ import annotations

import asyncio
from typing import Sequence

from app.llm.client import LLMClient
from app.llm.prompts import SEMANTIC_SYSTEM_PROMPT, build_semantic_user_prompt
from app.llm.schemas import SEMANTIC_SCHEMA
from app.models import Evidence, Keyword, KeywordResult, Segment, Transcript
from app.modules.normalizer import normalize
from app.modules.recall import recall_top_segments


def _verify_quote(quote: str, seg: Segment) -> bool:
    """Quote must appear as a substring in the segment (normalized)."""
    q = normalize(quote)
    return bool(q) and q in seg.text_normalized


async def _run_batch(
    *,
    transcript: Transcript,
    batch: list[Keyword],
    batch_idx: int,
    total: int,
    llm: LLMClient,
    recall_hints: dict[int, list[int]] | None,
    confidence_threshold: float,
) -> dict[int, tuple[bool, float, list[Evidence]]]:
    user = build_semantic_user_prompt(
        transcript=transcript, keywords=batch,
        batch_idx=batch_idx, total_batches=total,
        recall_hints=recall_hints,
    )
    try:
        resp = await llm.complete_json(
            system=SEMANTIC_SYSTEM_PROMPT, user=user,
            schema=SEMANTIC_SCHEMA, temperature=0.0, max_retries=1,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[semantic] batch {batch_idx} failed: {e}")
        return {k.idx: (False, 0.0, []) for k in batch}

    by_seg: dict[int, Segment] = {s.idx: s for s in transcript.segments}
    out: dict[int, tuple[bool, float, list[Evidence]]] = {}
    for item in resp.get("results", []):
        idx = item.get("idx")
        if idx is None:
            continue
        mentioned = bool(item.get("mentioned", False))
        confidence = float(item.get("confidence", 0.0))
        evidence_in = item.get("evidence", []) or []
        verified: list[Evidence] = []
        for ev in evidence_in:
            seg_idx = ev.get("seg_idx")
            quote = ev.get("quote", "")
            reason = ev.get("reason", "")
            seg = by_seg.get(seg_idx)
            if seg is None or not _verify_quote(quote, seg):
                continue
            verified.append(Evidence(
                seg_idx=seg_idx, start_sec=seg.start, end_sec=seg.end,
                quote=quote, reason=reason,
            ))
        # Anti-hallucination: mentioned only if we retained ≥1 verified quote
        # AND confidence clears threshold.
        final_hit = (mentioned and confidence >= confidence_threshold
                     and len(verified) >= 1)
        out[idx] = (final_hit, confidence, verified)

    # Fill defaults for missing keywords in this batch
    for k in batch:
        out.setdefault(k.idx, (False, 0.0, []))
    return out


async def match_semantic(
    transcript: Transcript,
    keywords: Sequence[Keyword],
    *,
    llm: LLMClient,
    batch_size: int = 15,
    concurrency: int = 5,
    enable_recall: bool = True,
    confidence_threshold: float = 0.5,
) -> list[KeywordResult]:
    kws = list(keywords)
    if not kws:
        return []

    recall_hints: dict[int, list[int]] | None = None
    if enable_recall:
        hints = recall_top_segments(transcript, kws, top_k=3)
        recall_hints = {kws[i].idx: hints[i] for i in range(len(kws))}

    batches = [kws[i:i + batch_size] for i in range(0, len(kws), batch_size)]
    total = len(batches)
    sem = asyncio.Semaphore(concurrency)

    async def _run(bidx: int, b: list[Keyword]):
        async with sem:
            # Only pass hints for keywords in this batch to keep prompt small.
            sub_hints = ({k.idx: recall_hints[k.idx] for k in b}
                         if recall_hints else None)
            return await _run_batch(
                transcript=transcript, batch=b, batch_idx=bidx + 1,
                total=total, llm=llm, recall_hints=sub_hints,
                confidence_threshold=confidence_threshold,
            )

    batch_results = await asyncio.gather(*[_run(i, b)
                                           for i, b in enumerate(batches)])
    merged: dict[int, tuple[bool, float, list[Evidence]]] = {}
    for br in batch_results:
        merged.update(br)

    results: list[KeywordResult] = []
    for k in kws:
        hit, conf, ev = merged.get(k.idx, (False, 0.0, []))
        results.append(KeywordResult(
            keyword=k,
            precision_hit=False,          # filled by aggregator merge
            precision_matches=[],
            semantic_hit=hit,
            semantic_confidence=conf,
            semantic_evidence=ev,
        ))
    return results
